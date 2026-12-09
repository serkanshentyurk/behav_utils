"""Tests for behav_utils.readouts.fit."""

import numpy as np
import pytest

from behav_utils.data.arrays import TrialArrays
from behav_utils.data.ops.filtering import filter_trials, pool_arrays
from behav_utils.readouts import compute_update_matrix
from behav_utils.readouts.fit import fit_update_matrix, matrix_error


def _score(choices, categories):
    """1 / 0 / NaN, as a task scores a 2-AFC trial."""
    out = (np.asarray(choices) == np.asarray(categories)).astype(float)
    out[np.isnan(np.asarray(choices, dtype=float))] = np.nan
    return out


class TestFitUpdateMatrix:
    """Tests for update matrix computation."""

    def test_shape(self, rng):
        """Output should be (n_bins, n_bins)."""
        n = 500
        stimuli = rng.uniform(-1, 1, n)
        categories = (stimuli > 0).astype(float)
        choices = categories.copy()

        um, _, _ = fit_update_matrix(stimuli, choices, correct=_score(choices, categories), n_bins=8)
        assert um.shape == (8, 8)

    def test_symmetric_data_symmetric_um(self, rng):
        """Symmetric behaviour should give roughly symmetric UM."""
        n = 5000
        stimuli = rng.uniform(-1, 1, n)
        categories = (stimuli > 0).astype(float)
        choices = categories.copy()  # perfect observer

        um, _, _ = fit_update_matrix(stimuli, choices, correct=_score(choices, categories), n_bins=8)
        # UM should be close to zero for a perfect observer
        assert np.nanmax(np.abs(um)) < 0.05

    def test_different_n_bins(self, rng):
        """Should work with different bin counts."""
        n = 500
        stimuli = rng.uniform(-1, 1, n)
        categories = (stimuli > 0).astype(float)
        choices = rng.choice([0.0, 1.0], n)

        for n_bins in [4, 6, 8, 10]:
            um, _, _ = fit_update_matrix(
                stimuli, choices, correct=_score(choices, categories), n_bins=n_bins)
            assert um.shape == (n_bins, n_bins)


    def test_correctness_must_be_given_by_keyword(self, rng):
        stimuli = rng.uniform(-1, 1, 50)
        categories = (stimuli > 0).astype(float)
        with pytest.raises(TypeError):
            fit_update_matrix(stimuli, categories, categories)

    def test_the_session_path_needs_prev_correct(self, rng):
        stimuli = rng.uniform(-1, 1, 50)
        with pytest.raises(ValueError, match='prev_correct'):
            fit_update_matrix(stimuli, (stimuli > 0).astype(float), correct=np.ones(50), prev_stimuli=stimuli,
                              prev_choices=np.ones(50))


class TestMatrixError:
    """Tests for matrix_error (MSE between UMs)."""

    def test_identical_matrices(self):
        """Error between identical matrices should be zero."""
        um = np.random.default_rng(42).uniform(-0.1, 0.1, (8, 8))
        err = matrix_error(um, um)
        assert err == pytest.approx(0.0)

    def test_nan_handling(self):
        """NaN cells should be excluded from error."""
        um1 = np.ones((8, 8)) * 0.1
        um2 = np.ones((8, 8)) * 0.2
        um1[0, 0] = np.nan
        um2[0, 0] = np.nan

        err = matrix_error(um1, um2)
        assert not np.isnan(err)
        assert err == pytest.approx(0.01)  # (0.1)^2

    def test_commutative(self):
        """matrix_error(a, b) == matrix_error(b, a)."""
        rng = np.random.default_rng(42)
        um1 = rng.uniform(-0.1, 0.1, (8, 8))
        um2 = rng.uniform(-0.1, 0.1, (8, 8))
        assert matrix_error(um1, um2) == pytest.approx(matrix_error(um2, um1))


class TestUpdateMatrixReadout:
    def test_pooled_shape(self, synthetic_animal):
        clean = filter_trials(synthetic_animal.sessions[:5])
        um = compute_update_matrix(TrialArrays.from_sessions(clean))
        assert um.matrix.shape == (8, 8) and um.n_trials > 0

    def test_prev_equals_adjacency_on_opto_free(self, synthetic_animal):
        clean = filter_trials(synthetic_animal.sessions[:5])
        p = pool_arrays(clean)
        um_adj, _, _ = fit_update_matrix(
            p['stimuli'], p['choices'], correct=p['correct'],
            no_response=p['no_response'], not_blockstart=p['prev_has_prev'])
        um = compute_update_matrix(TrialArrays.from_pooled(p)).matrix
        assert np.allclose(um, um_adj, equal_nan=True)


class TestUpdateMatrixOpto:
    def _opto_sessions(self, animal):
        return [s for s in animal.sessions if np.asarray(s.trials.opto_on).any()]

    def test_opto_subset_uses_frozen_prev(self, synthetic_opto_animal):
        """On an opto-only subset the predecessor is the true one, not subset adjacency."""
        opto = self._opto_sessions(synthetic_opto_animal)
        trials_opto = filter_trials(opto, mask_fn=lambda s: s.trials.opto_on == 1)
        p = pool_arrays(trials_opto)
        um = compute_update_matrix(TrialArrays.from_pooled(p)).matrix
        um_wrong, _, _ = fit_update_matrix(
            p['stimuli'], p['choices'], correct=p['correct'],
            no_response=p['no_response'], not_blockstart=p['prev_has_prev'])
        assert np.isfinite(um).any(), 'UM all-NaN: not enough opto trials to test'
        assert not np.allclose(um, um_wrong, equal_nan=True)

    def test_post_opto_mask_runs(self, synthetic_opto_animal):
        opto = self._opto_sessions(synthetic_opto_animal)
        post = filter_trials(opto, mask_fn=lambda s: s.trials.prev_opto_on == 1)
        assert compute_update_matrix(TrialArrays.from_sessions(post)).matrix.shape == (8, 8)


def _repeats_after_errors(n, rng, *, shift=0.3, sigma=0.3):
    """A 2-AFC agent with a fixed boundary at 0 that leans towards its previous choice after an error only: P(B)
    moves by ``shift`` towards the side it just chose, and not at all after a correct trial."""
    from scipy.stats import norm
    stimuli = rng.uniform(-1, 1, n)
    categories = (stimuli > 0).astype(float)
    choices = np.zeros(n)
    for t in range(n):
        p_b = norm.cdf(stimuli[t] / sigma)
        if t > 0 and choices[t - 1] != categories[t - 1]:
            p_b += shift if choices[t - 1] == 1 else -shift
        choices[t] = float(rng.random() < np.clip(p_b, 0.0, 1.0))
    return stimuli, categories, choices


class TestPostError:
    """``trial_filter='post_error'``: the pairs whose previous trial was an error."""

    def test_post_correct_and_post_error_split_the_scored_pairs(self, rng):
        stimuli, categories, choices = _repeats_after_errors(3000, rng)
        choices[rng.random(3000) < 0.05] = np.nan                 # some no-response trials, which have no score
        correct = _score(choices, categories)
        counts = {f: fit_update_matrix(stimuli, choices, correct=correct, trial_filter=f)[2]
                  for f in ('post_correct', 'post_error', 'all')}
        assert counts['post_error']['total_trials'] > 0
        assert (counts['post_correct']['total_trials'] + counts['post_error']['total_trials']
                == counts['all']['total_trials'])
        assert np.array_equal(counts['post_correct']['bin_counts'] + counts['post_error']['bin_counts'],
                              counts['all']['bin_counts'])

    def test_post_correct_is_unchanged_by_errors_elsewhere(self, rng):
        """Post-correct pairs do not see what follows an error: the agent's matrix after correct trials is flat."""
        stimuli, categories, choices = _repeats_after_errors(20000, rng)
        um, _, _ = fit_update_matrix(stimuli, choices, correct=_score(choices, categories), n_bins=4,
                                     trial_filter='post_correct')
        assert np.nanmax(np.abs(um)) < 0.05

    def test_after_an_error_the_matrix_follows_the_previous_choice(self, rng):
        """After an error on an A sound the agent chose B, so P(B) rises in the A columns and falls in the B ones."""
        stimuli, categories, choices = _repeats_after_errors(20000, rng)
        um, _, info = fit_update_matrix(stimuli, choices, correct=_score(choices, categories), n_bins=4,
                                        trial_filter='post_error')
        assert info['trial_filter'] == 'post_error'
        profile = np.nanmean(um, axis=0)                          # prev bins: -1..-0.5, -0.5..0, 0..0.5, 0.5..1
        assert np.isfinite(profile[1:3]).all()
        assert profile[1] > 0.1 and profile[2] < -0.1

    @pytest.mark.parametrize('trial_filter', ['post_correct', 'post_error', 'all'])
    def test_session_path_equals_adjacency(self, synthetic_animal, trial_filter):
        clean = filter_trials(synthetic_animal.sessions[:5])
        p = pool_arrays(clean)
        um_adj, _, _ = fit_update_matrix(
            p['stimuli'], p['choices'], correct=p['correct'], trial_filter=trial_filter,
            no_response=p['no_response'], not_blockstart=p['prev_has_prev'])
        um_prev, _, _ = fit_update_matrix(
            p['stimuli'], p['choices'], correct=p['correct'], trial_filter=trial_filter,
            no_response=p['no_response'], prev_stimuli=p['prev_stimuli'], prev_choices=p['prev_choices'],
            prev_correct=p['prev_correct'])
        um = compute_update_matrix(TrialArrays.from_pooled(p), trial_filter=trial_filter)
        assert um.trial_filter == trial_filter
        assert np.allclose(um.matrix, um_adj, equal_nan=True)
        assert np.allclose(um_prev, um_adj, equal_nan=True)

    def test_unknown_filter(self, rng):
        stimuli = rng.uniform(-1, 1, 50)
        categories = (stimuli > 0).astype(float)
        with pytest.raises(ValueError, match='post_error'):
            fit_update_matrix(stimuli, categories, correct=_score(categories, categories), trial_filter='errors')
        with pytest.raises(ValueError, match='post_error'):
            compute_update_matrix(TrialArrays.from_pooled(pool_arrays([])), trial_filter='errors')
