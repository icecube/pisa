"""
Gradient of the fit loss with respect to the free parameters, exact for the
parameters that only scale event weights, for use as MIGRAD's gradient in
`Analysis._fit_iminuit` (``method_kwargs = {"gradient": "analytic"}``).

Idea
----
In a pipeline such as

    data loader -> flux.honda_ip -> flux.mceq_barr -> osc.prob3
    -> xsec.genie_sys -> xsec.dis_sys -> aeff.aeff -> utils.hist

every stage after the flux stage only multiplies the event weights, so

    w_i = c_i * (P_e,i * flux_e,i + P_mu,i * flux_mu,i)
          * f_genie,i * f_dis,i * aeff_scale * (nutau_norm) * ...

and each expected bin count is m_b = sum_{i in b} w_i (plus the other
pipelines). With dL/dm_b from the metric, the derivative of the loss L
with respect to a parameter p is

    dL/dp = sum_b dL/dm_b * sum_{i in b} dw_i/dp,

and dw_i/dp is known in closed form for
  - the `mceq_barr` flux parameters (Barr parameters, `delta_index`),
  - the `genie_sys` and `dis_sys` parameters (per-event polynomials),
  - the `aeff` normalisations (`aeff_scale`, `nutau_norm`, ...) and the
    `weight_scale` of a pipeline with an `aeff.weight` stage.
So one pass over the events replaces two template evaluations per
parameter. All other free parameters (e.g. oscillation parameters, or any
parameter of a pipeline with a stage not listed here, such as
hypersurfaces) get central differences of the full loss, so the gradient is
always complete; only its cost depends on how many parameters are analytic.

The metric enters only through dL/dm_b (`loss_bin_derivative`). Only `llh`
is implemented; metrics that depend on the bins through m_b and sum w^2
(e.g. `mod_chi2`, `mcllh_eff`) can be added there, with an extra
per-event term 2 w_i dL/ds_b.

Every call checks that the event weights rebuild the binned weights of the
hist stage, as a guard against stages this module does not know about.
"""

import numpy as np

from pisa import FTYPE
from pisa.core.map import MapSet
from pisa.utils.log import logging
from pisa.utils.stats import SMALL_POS, METRICS_TO_MAXIMIZE, LLH_METRICS

__all__ = ['AnalyticGradient', 'loss_bin_derivative', 'loss_value',
           'test_AnalyticGradient']

__author__ = 'J.P. Yanez'

__license__ = '''Copyright (c) 2014-2026, The IceCube Collaboration

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.'''


SUPPORTED_METRICS = ['llh']
"""Metrics for which dL/dm_b is implemented"""

EVENT_WEIGHT_STAGES = ['honda_ip', 'mceq_barr', 'prob3', 'genie_sys', 'dis_sys', 'aeff']
"""Stages (class names) between the data loader and the hist stage whose
effect on the event weights is known here"""

LINEAR_OUTPUT_STAGES = ['hist', 'kde']
"""Stages (class names) whose output is linear in the event weights"""

AEFF_NORMALISATIONS = ['aeff_scale', 'nutau_cc_norm', 'nutau_norm', 'nu_nc_norm']
"""Normalisation params of the aeff.aeff stage"""


def loss_bin_derivative(metric, observed, expected):
    """
    Derivative of the minimized loss with respect to the expected count of
    each bin.

    Parameters
    ----------
    metric : str
        PISA metric name, one of `SUPPORTED_METRICS`.
    observed : np.ndarray
        Data counts, flat over the analysis bins.
    expected : np.ndarray
        Expected counts, same shape.

    Returns
    -------
    np.ndarray
        dL/dm_b, same shape, with L the loss the minimizer sees (-llh).
        Zero for bins with a nan count (masked by PISA) and where the
        expected count is clipped at SMALL_POS.
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"AnalyticGradient: metric '{metric}' not implemented;"
                         f" supported: {SUPPORTED_METRICS}")
    # llh_b = d ln m - m - (d ln d - d)  ->  d(-llh_b)/dm = 1 - d/m
    dloss_dm = np.zeros(expected.size)
    ok = np.isfinite(observed) & np.isfinite(expected)
    ok[ok] = expected[ok] > SMALL_POS
    dloss_dm[ok] = 1. - observed[ok] / expected[ok]
    return dloss_dm


def loss_value(metric, observed, expected):
    """
    Data part of the minimized loss, as PISA computes it (-llh).

    Parameters
    ----------
    metric : str
        One of `SUPPORTED_METRICS`.
    observed, expected : np.ndarray
        Flat over the analysis bins.

    Returns
    -------
    float
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"AnalyticGradient: metric '{metric}' not implemented;"
                         f" supported: {SUPPORTED_METRICS}")
    # Bins with a nan count are masked by PISA
    valid = np.isfinite(observed) & np.isfinite(expected)
    observed = observed[valid]
    expected = np.clip(expected[valid], SMALL_POS, np.inf)
    llh_bins = observed * np.log(expected) - expected
    # Stirling term, data only; 0 ln 0 = 0
    positive = observed > 0
    llh_bins[positive] -= observed[positive] * np.log(observed[positive]) - observed[positive]
    return -np.sum(llh_bins)


def _flat_sum(mapset):
    """Sum of the nominal values of all maps of a MapSet, flattened."""
    total = None
    for one_map in mapset:
        values = np.asarray(one_map.nominal_values, dtype=np.float64).ravel()
        if total is None:
            total = values.copy()
        else:
            total += values
    return total


class AnalyticGradient():
    """
    Gradient of the minimized loss (metric plus priors) with respect to the
    rescaled ([0, 1]) free params of a DistributionMaker. Callable as
    ``gradient(x, hypo_maker, data_dist, metric)``, the interface of the
    `gradient` option of `Analysis._fit_iminuit`.

    Parameters
    ----------
    step : float
        Central-difference step for the params without an analytic
        derivative, in rescaled units (one-sided next to a range edge).
    prior_step : float
        Central-difference step for the prior of the analytic params (only
        the prior function is evaluated), in rescaled units.
    rebuild_tol : float or None
        Allowed relative difference between the binned weights of the hist
        stage and their rebuild from the event weights. None: 1e-9 in
        double precision, 1e-4 in single precision.
    numerical_params : list of str or None
        Force central differences for these params (e.g. for checks).
    """

    def __init__(self, step=1e-4, prior_step=1e-6, rebuild_tol=None,
                 numerical_params=None):
        self.step = step
        self.prior_step = prior_step
        if rebuild_tol is None:
            rebuild_tol = 1e-9 if FTYPE == np.float64 else 1e-4
        self.rebuild_tol = rebuild_tol
        self.numerical_params = []
        if numerical_params is not None:
            self.numerical_params = list(numerical_params)
        self._bin_index = {}
        """(pipeline name, container name) -> flat bin of each event (-1 outside)"""
        self.n_calls = 0
        self._reported = False

    def __deepcopy__(self, memo):
        # Fit settings are deep-copied by `Analysis.fit_recursively`; keep one
        # object so that its bin cache and call counter are shared
        return self

    @staticmethod
    def classify_pipeline(pipeline):
        """
        Which kind of analytic treatment a pipeline allows.

        Parameters
        ----------
        pipeline : pisa.core.pipeline.Pipeline

        Returns
        -------
        dict
            'kind' : 'events' (data loader, stages of EVENT_WEIGHT_STAGES,
            hist), 'weight' (an aeff.weight stage followed only by
            LINEAR_OUTPUT_STAGES) or None; and the stage objects by class
            name ('stages').
        """
        stages = {}
        names = []
        for stage in pipeline.stages:
            names.append(stage.__class__.__name__)
            stages[stage.__class__.__name__] = stage
        info = {'kind': None, 'stages': stages}

        # Event-weight pipeline: loader(s), known weight stages, hist last
        is_loader = []
        for stage in pipeline.stages:
            is_loader.append(stage.__class__.__module__.startswith('pisa.stages.data.'))
        if len(names) > 1 and names[-1] == 'hist' and is_loader[0]:
            known = True
            for i in range(1, len(names) - 1):
                if not (is_loader[i] or names[i] in EVENT_WEIGHT_STAGES):
                    known = False
            if known:
                info['kind'] = 'events'
                return info

        # Pipeline scaled by aeff.weight, with linear stages after it
        if 'weight' in names:
            after = names[names.index('weight') + 1:]
            linear_after = True
            for one_name in after:
                if one_name not in LINEAR_OUTPUT_STAGES:
                    linear_after = False
            if linear_after:
                info['kind'] = 'weight'
        return info

    @staticmethod
    def mceq_param_gradients(flux_stage):
        """
        Which MCEq gradients each Barr parameter moves, and by how much.

        In mceq_barr the pi- parameters follow the pi+ ones through the pion
        ratio, p- = (1 + p+) / (1 + pion_ratio) - 1, so d p-/d p+ =
        1 / (1 + pion_ratio). Kaon parameters move one gradient each.

        Parameters
        ----------
        flux_stage : pisa.stages.flux.mceq_barr.mceq_barr

        Returns
        -------
        dict
            Param name -> list of (gradient index, d gradient param / d param).
        """
        pion_ratio = flux_stage.params.pion_ratio.value.m_as('dimensionless')
        gradient_indices = flux_stage.gradient_param_indices
        param_gradients = {}
        for letter in 'abcdefghi':
            one_list = []
            if letter + '+' in gradient_indices:
                one_list.append((gradient_indices[letter + '+'], 1.))
            if letter + '-' in gradient_indices:
                one_list.append((gradient_indices[letter + '-'], 1. / (1. + pion_ratio)))
            param_gradients[f'barr_{letter}_Pi'] = one_list
        for letter in 'wxyz':
            one_list = []
            if letter + '+' in gradient_indices:
                one_list.append((gradient_indices[letter + '+'], 1.))
            param_gradients[f'barr_{letter}_K'] = one_list
            one_list = []
            if letter + '-' in gradient_indices:
                one_list.append((gradient_indices[letter + '-'], 1.))
            param_gradients[f'barr_{letter}_antiK'] = one_list
        return param_gradients

    def pipeline_analytic_params(self, info):
        """
        Names of the params a pipeline lets us differentiate analytically.

        Parameters
        ----------
        info : dict
            From `classify_pipeline`.

        Returns
        -------
        list of str
        """
        stages = info['stages']
        names = []
        if info['kind'] == 'events':
            # The flux enters the weights through the oscillation stage
            if 'mceq_barr' in stages and 'prob3' in stages:
                names.append('delta_index')
                for one_name in self.mceq_param_gradients(stages['mceq_barr']):
                    names.append(one_name)
            if 'genie_sys' in stages:
                for one_name in stages['genie_sys'].interactions:
                    names.append(one_name)
            if 'dis_sys' in stages:
                if stages['dis_sys'].combine_components:
                    names.append('dis_csms')
                else:
                    names.append('dis_csms_tot')
                    names.append('dis_csms_diff')
            if 'aeff' in stages:
                for one_name in AEFF_NORMALISATIONS:
                    names.append(one_name)
        elif info['kind'] == 'weight':
            names.append('weight_scale')
        return names

    def analytic_plan(self, hypo_maker):
        """
        Decide which free params get an analytic derivative: those that every
        pipeline using them can differentiate.

        Parameters
        ----------
        hypo_maker : pisa.core.distribution_maker.DistributionMaker

        Returns
        -------
        tuple
            (list of pipeline infos from `classify_pipeline`, each with an
            added 'analytic' list of the analytic free params it uses;
            set of analytic free param names)
        """
        free_names = hypo_maker.params.free.names
        infos = []
        analytic = set()
        not_analytic = set(self.numerical_params)
        for pipeline in hypo_maker:
            info = self.classify_pipeline(pipeline)
            info['pipeline'] = pipeline
            pipeline_params = pipeline.params.names
            pipeline_analytic = self.pipeline_analytic_params(info)
            for one_name in free_names:
                if one_name not in pipeline_params:
                    continue
                if one_name in pipeline_analytic:
                    analytic.add(one_name)
                else:
                    not_analytic.add(one_name)
            infos.append(info)
        analytic = analytic - not_analytic
        for info in infos:
            info['analytic'] = []
            for one_name in info['pipeline'].params.names:
                if one_name in analytic:
                    info['analytic'].append(one_name)
        return infos, analytic

    def bin_index(self, pipeline, container, binning):
        """
        Flat index of each event's bin, -1 outside the binning (C order of
        the map, as `Map.hist.ravel()`). Cached per container.

        Parameters
        ----------
        pipeline : pisa.core.pipeline.Pipeline
        container : pisa.core.container.Container
        binning : pisa.core.binning.MultiDimBinning

        Returns
        -------
        np.ndarray of int
        """
        key = (pipeline.name, container.name)
        if key in self._bin_index:
            return self._bin_index[key]
        original_representation = container.representation
        container.representation = 'events'
        flat = np.zeros(container.size, dtype=np.int64)
        inside = np.ones(container.size, dtype=bool)
        for one_dim in binning:
            edges = one_dim.bin_edges.m
            values = np.asarray(container[one_dim.name], dtype=np.float64)
            idx = np.searchsorted(edges, values, side='right') - 1
            # the last edge belongs to the last bin, as in numpy histograms
            idx[values == edges[-1]] = len(edges) - 2
            inside &= (idx >= 0) & (idx < len(edges) - 1)
            flat = flat * (len(edges) - 1) + np.clip(idx, 0, len(edges) - 2)
        flat[~inside] = -1
        container.representation = original_representation
        self._bin_index[key] = flat
        return flat

    def mceq_flux_derivatives(self, flux_stage, container, flux_params):
        """
        Derivative of the per-event flux (nue and numu columns) with respect
        to the flux params, following `mceq_barr.apply_sys_loop(_rel)`:

            flux = N s + sum_k A_k p_k,   s = (E / E_pivot)^delta_index,
            A_k = N G_k / (M s) (relative gradients) or G_k (absolute),

        with N the nominal flux, M the MCEq nominal flux and G_k the MCEq
        gradients. Events whose flux was clipped at 0 get no derivative.

        Parameters
        ----------
        flux_stage : pisa.stages.flux.mceq_barr.mceq_barr
        container : pisa.core.container.Container
            In the events representation.
        flux_params : list of str
            Free flux params ('delta_index' and Barr names).

        Returns
        -------
        dict
            Param name -> np.ndarray (n_events, 2), d flux / d param.
        """
        delta_index = flux_stage.params.delta_index.value.m_as('dimensionless')
        energy_pivot = flux_stage.params.energy_pivot.value.m_as('GeV')
        if flux_stage.use_honda_nominal_flux and container['nubar'] < 0:
            nominal_flux = container['nubar_flux_nominal']
        else:
            nominal_flux = container['nu_flux_nominal']
        nominal_flux = np.asarray(nominal_flux, dtype=np.float64)[:, :2]
        mceq_flux = np.asarray(container['nu_flux_mceq'], dtype=np.float64)[:, :2]
        gradients = container['gradients']
        nu_flux = np.asarray(container['nu_flux'], dtype=np.float64)[:, :2]
        log_energy_ratio = np.log(np.asarray(container['true_energy'], dtype=np.float64)
                                  / energy_pivot)
        spec_scale = np.exp(delta_index * log_energy_ratio)

        # Flux shift per unit gradient param
        if flux_stage.use_relative_gradients:
            gradient_factor = nominal_flux / (mceq_flux * spec_scale[:, None])
        else:
            gradient_factor = np.ones(nominal_flux.shape)
        # Events with a clipped (negative) flux do not move
        moving = nu_flux > 0.

        param_gradients = self.mceq_param_gradients(flux_stage)
        derivatives = {}
        for one_param in flux_params:
            if one_param == 'delta_index':
                continue
            one_derivative = np.zeros(nominal_flux.shape)
            for gradient_idx, chain_factor in param_gradients[one_param]:
                one_derivative += chain_factor * np.asarray(gradients[:, :2, gradient_idx],
                                                            dtype=np.float64)
            derivatives[one_param] = np.where(moving, one_derivative * gradient_factor, 0.)

        if 'delta_index' in flux_params:
            # d(N s)/d delta = ln(E/E0) N s; with relative gradients the Barr
            # term carries 1/s, so it adds -ln(E/E0) * (Barr term)
            nominal_term = nominal_flux * spec_scale[:, None]
            if flux_stage.use_relative_gradients:
                barr_term = nu_flux - nominal_term
                one_derivative = log_energy_ratio[:, None] * (nominal_term - barr_term)
            else:
                one_derivative = log_energy_ratio[:, None] * nominal_term
            derivatives['delta_index'] = np.where(moving, one_derivative, 0.)
        return derivatives

    @staticmethod
    def genie_log_derivatives(genie_stage, container, genie_params):
        """
        d ln(f_genie) / d param per event, with
        f_genie = prod_k (1 + (L_k + Q_k p_k) p_k), floored at 0 by the stage
        (no derivative there).

        Returns
        -------
        dict
            Param name -> np.ndarray (n_events,)
        """
        terms = {}
        factor = np.ones(container.size)
        for interaction, short_name in zip(genie_stage.interactions, genie_stage.names):
            value = genie_stage.params[interaction].value.m_as('dimensionless')
            linear_fit = np.asarray(container['linear_fit_' + short_name], dtype=np.float64)
            quad_fit = np.asarray(container['quad_fit_' + short_name], dtype=np.float64)
            one_term = 1. + (linear_fit + quad_fit * value) * value
            terms[interaction] = (one_term, linear_fit + 2. * quad_fit * value)
            factor = factor * one_term
        positive = factor > 0.
        log_derivatives = {}
        for interaction in genie_params:
            one_term, one_slope = terms[interaction]
            one_log_derivative = np.zeros(container.size)
            one_log_derivative[positive] = one_slope[positive] / one_term[positive]
            log_derivatives[interaction] = one_log_derivative
        return log_derivatives

    @staticmethod
    def dis_log_derivatives(dis_stage, container, dis_params):
        """
        d ln(f_dis) / d param per event, with
        f_dis = (1 + D_tot csms_tot) (1 + D_diff csms_diff), floored at 0.

        Returns
        -------
        dict
            Param name -> np.ndarray (n_events,)
        """
        if dis_stage.combine_components:
            csms_tot = dis_stage.params.dis_csms.value.m_as('dimensionless')
            csms_diff = csms_tot
        else:
            csms_tot = dis_stage.params.dis_csms_tot.value.m_as('dimensionless')
            csms_diff = dis_stage.params.dis_csms_diff.value.m_as('dimensionless')
        correction_tot = np.asarray(container['dis_correction_total'], dtype=np.float64)
        correction_diff = np.asarray(container['dis_correction_diff'], dtype=np.float64)
        term_tot = 1. + correction_tot * csms_tot
        term_diff = 1. + correction_diff * csms_diff
        positive = term_tot * term_diff > 0.
        log_tot = np.zeros(container.size)
        log_diff = np.zeros(container.size)
        log_tot[positive] = correction_tot[positive] / term_tot[positive]
        log_diff[positive] = correction_diff[positive] / term_diff[positive]
        log_derivatives = {}
        for one_param in dis_params:
            if one_param == 'dis_csms_tot':
                log_derivatives[one_param] = log_tot
            elif one_param == 'dis_csms_diff':
                log_derivatives[one_param] = log_diff
            elif one_param == 'dis_csms':
                log_derivatives[one_param] = log_tot + log_diff
        return log_derivatives

    def events_pipeline_derivatives(self, info, dloss_dm):
        """
        Analytic dL/dp (data term, physical units) of an 'events' pipeline,
        summed over the events of all its containers.

        Parameters
        ----------
        info : dict
            From `analytic_plan`, at the current params with outputs computed.
        dloss_dm : np.ndarray
            dL/dm_b, flat over the bins.

        Returns
        -------
        dict
            Param name -> float
        """
        pipeline = info['pipeline']
        stages = info['stages']
        binning = stages['hist'].apply_mode

        # Sort the params by the kind of derivative
        flux_names = []
        if 'mceq_barr' in stages:
            flux_names = ['delta_index'] + list(self.mceq_param_gradients(stages['mceq_barr']))
        genie_names = []
        if 'genie_sys' in stages:
            genie_names = stages['genie_sys'].interactions
        flux_params = []
        genie_params = []
        dis_params = []
        norm_params = []
        for one_param in info['analytic']:
            if one_param in flux_names:
                flux_params.append(one_param)
            elif one_param in genie_names:
                genie_params.append(one_param)
            elif one_param in ['dis_csms', 'dis_csms_tot', 'dis_csms_diff']:
                dis_params.append(one_param)
            elif one_param in AEFF_NORMALISATIONS:
                norm_params.append(one_param)

        derivatives = {}
        for one_param in info['analytic']:
            derivatives[one_param] = 0.

        for container in pipeline.data:
            original_representation = container.representation
            idx = self.bin_index(pipeline, container, binning)
            in_bins = idx >= 0

            # Guard: the event weights must rebuild the hist stage output
            container.representation = binning
            binned_weight = np.asarray(container['weights'], dtype=np.float64).ravel()
            container.representation = 'events'
            event_weight = np.asarray(container['weights'], dtype=np.float64)
            rebuilt = np.bincount(idx[in_bins], weights=event_weight[in_bins],
                                  minlength=binning.size)
            scale = max(np.max(np.abs(binned_weight)), 1e-300)
            max_diff = np.max(np.abs(rebuilt - binned_weight)) / scale
            if max_diff > self.rebuild_tol:
                raise ValueError(f"AnalyticGradient: events do not rebuild the binned weights"
                                 f" of {pipeline.name}/{container.name}"
                                 f" (max rel diff {max_diff:.2e})")

            # dL/dm of the bin of each event, and dL/dm * w (0 outside the
            # binning, where weights may be nan)
            event_dloss = np.zeros(container.size)
            event_dloss[in_bins] = dloss_dm[idx[in_bins]]
            weighted_dloss = np.zeros(container.size)
            weighted_dloss[in_bins] = event_dloss[in_bins] * event_weight[in_bins]

            # Flux params: w = c (P_e flux_e + P_mu flux_mu)
            if len(flux_params) > 0:
                nu_flux = np.asarray(container['nu_flux'], dtype=np.float64)
                prob_e = np.asarray(container['prob_e'], dtype=np.float64)
                prob_mu = np.asarray(container['prob_mu'], dtype=np.float64)
                flux_term = prob_e * nu_flux[:, 0] + prob_mu * nu_flux[:, 1]
                safe = flux_term > 0.
                safe &= in_bins
                c_factor = np.zeros(container.size)
                c_factor[safe] = event_weight[safe] / flux_term[safe]
                event_factor = event_dloss * c_factor
                flux_derivatives = self.mceq_flux_derivatives(stages['mceq_barr'], container,
                                                              flux_params)
                for one_param in flux_params:
                    one_derivative = flux_derivatives[one_param]
                    derivatives[one_param] += np.sum(event_factor * (prob_e * one_derivative[:, 0]
                                                                     + prob_mu * one_derivative[:, 1]))

            # Cross-section factors: dw/dp = w d ln f / dp
            if len(genie_params) > 0:
                log_derivatives = self.genie_log_derivatives(stages['genie_sys'], container,
                                                             genie_params)
                for one_param in genie_params:
                    derivatives[one_param] += np.sum(weighted_dloss * log_derivatives[one_param])
            if len(dis_params) > 0:
                log_derivatives = self.dis_log_derivatives(stages['dis_sys'], container,
                                                           dis_params)
                for one_param in dis_params:
                    derivatives[one_param] += np.sum(weighted_dloss * log_derivatives[one_param])

            # Normalisations of aeff.aeff (same container selection as the stage)
            aeff_params = stages['aeff'].params if 'aeff' in stages else None
            sum_weighted_dloss = np.sum(weighted_dloss)
            for one_param in norm_params:
                applies = one_param == 'aeff_scale'
                if one_param == 'nutau_cc_norm':
                    applies = container.name in ['nutau_cc', 'nutaubar_cc']
                elif one_param == 'nutau_norm':
                    applies = 'nutau' in container.name
                elif one_param == 'nu_nc_norm':
                    applies = 'nc' in container.name
                if applies:
                    value = aeff_params[one_param].value.m_as('dimensionless')
                    derivatives[one_param] += sum_weighted_dloss / value

            container.representation = original_representation
        return derivatives

    def prior_gradient(self, one_param, metric):
        """
        d(sign * prior penalty) / dx for one param, x its rescaled value, by
        central differences of the prior function alone (no template).

        Returns
        -------
        float
        """
        prior = one_param.prior
        if prior is None or prior.kind == 'uniform':
            return 0.
        sign = -1. if metric in METRICS_TO_MAXIMIZE else +1.
        penalty_function = prior.llh if metric in LLH_METRICS else prior.chi2
        step = self.prior_step * (one_param.range[1] - one_param.range[0])
        penalty_up = penalty_function(one_param.value + step)
        penalty_down = penalty_function(one_param.value - step)
        return sign * (penalty_up - penalty_down) / (2. * self.prior_step)

    def loss(self, hypo_maker, observed, metric):
        """
        Minimized loss at the hypo_maker's current params: metric plus
        priors, with PISA's sign (llh is maximized, so L = -(llh + priors)).

        Returns
        -------
        float
        """
        expected = _flat_sum(hypo_maker.get_outputs(return_sum=True))
        sign = -1. if metric in METRICS_TO_MAXIMIZE else +1.
        return (loss_value(metric, observed, expected)
                + sign * hypo_maker.params.priors_penalty(metric=metric))

    def __call__(self, x, hypo_maker, data_dist, metric):
        """
        Gradient at rescaled free params `x`.

        Parameters
        ----------
        x : array_like
            Rescaled free param values, in hypo_maker.params.free order.
        hypo_maker : pisa.core.distribution_maker.DistributionMaker
        data_dist : pisa.core.map.MapSet
        metric : str or list of str
            A single metric of `SUPPORTED_METRICS`.

        Returns
        -------
        np.ndarray
            dL/dx, L the loss the minimizer sees.
        """
        if isinstance(metric, str):
            metric = [metric]
        if len(metric) != 1 or metric[0] not in SUPPORTED_METRICS:
            raise ValueError(f"AnalyticGradient supports a single metric of {SUPPORTED_METRICS},"
                             f" got {metric}")
        metric = metric[0]
        if hypo_maker.__class__.__name__ != 'DistributionMaker':
            raise ValueError('AnalyticGradient supports a DistributionMaker only')
        if not isinstance(data_dist, MapSet):
            raise ValueError('AnalyticGradient supports a single MapSet of data')
        self.n_calls += 1
        x = np.asarray(x, dtype=np.float64)
        free_params = hypo_maker.params.free
        names = free_params.names
        grad = np.zeros(x.size)
        observed = _flat_sum(data_dist)

        # Model at x, per pipeline
        hypo_maker._set_rescaled_free_params(x)  # pylint: disable=protected-access
        pipeline_expected = []
        for one_output in hypo_maker.get_outputs(return_sum=False):
            pipeline_expected.append(_flat_sum(one_output))
        expected = np.sum(pipeline_expected, axis=0)
        dloss_dm = loss_bin_derivative(metric, observed, expected)

        # Analytic data term (physical units), summed over the pipelines
        infos, analytic = self.analytic_plan(hypo_maker)
        if not self._reported:
            logging.info('AnalyticGradient: analytic params %s; central differences for %s',
                         sorted(analytic), [n for n in names if n not in analytic])
            self._reported = True
        derivatives = {}
        for one_name in analytic:
            derivatives[one_name] = 0.
        for info, one_expected in zip(infos, pipeline_expected):
            if len(info['analytic']) == 0:
                continue
            if info['kind'] == 'events':
                pipeline_derivatives = self.events_pipeline_derivatives(info, dloss_dm)
                for one_name, one_value in pipeline_derivatives.items():
                    derivatives[one_name] += one_value
            elif info['kind'] == 'weight':
                # The pipeline output is proportional to weight_scale;
                # dloss_dm is 0 in masked bins, where the output may be nan
                weight_scale = info['stages']['weight'].params.weight_scale.value.m_as('dimensionless')
                valid = dloss_dm != 0.
                derivatives['weight_scale'] += (np.sum(dloss_dm[valid] * one_expected[valid])
                                                / weight_scale)

        # Analytic params: chain rule to rescaled units, plus the prior
        for i, one_name in enumerate(names):
            if one_name not in derivatives:
                continue
            one_param = free_params[one_name]
            if one_param.scales_as_log:
                raise ValueError(f'AnalyticGradient: log-scaled param {one_name}')
            width = (one_param.range[1] - one_param.range[0]).m_as('dimensionless')
            grad[i] = derivatives[one_name] * width + self.prior_gradient(one_param, metric)

        # Other params: central differences of the full loss
        for i, one_name in enumerate(names):
            if one_name in derivatives:
                continue
            up = x.copy()
            down = x.copy()
            up[i] = min(x[i] + self.step, 1.)
            down[i] = max(x[i] - self.step, 0.)
            hypo_maker._set_rescaled_free_params(up)  # pylint: disable=protected-access
            value_up = self.loss(hypo_maker, observed, metric)
            hypo_maker._set_rescaled_free_params(down)  # pylint: disable=protected-access
            value_down = self.loss(hypo_maker, observed, metric)
            grad[i] = (value_up - value_down) / (up[i] - down[i])

        hypo_maker._set_rescaled_free_params(x)  # pylint: disable=protected-access
        return grad


def test_AnalyticGradient():
    """
    Compare AnalyticGradient with central differences of the loss for the
    example pipeline with the MCEq Barr flux stage (flux, oscillation and
    normalisation params free), at a point away from the Asimov truth.
    """
    from collections import OrderedDict
    from pisa import ureg
    from pisa.core.distribution_maker import DistributionMaker
    from pisa.core.param import Param, ParamSet, ParamSelector
    from pisa.utils.config_parser import parse_pipeline_config

    # Example pipeline, with flux.mceq_barr in place of flux.barr_simple
    config = parse_pipeline_config('settings/pipeline/example.cfg')
    mceq_params = []
    free_flux = ['delta_index', 'barr_g_Pi', 'barr_w_K']
    for one_name in ['barr_%s_Pi' % letter for letter in 'abcdefghi'] \
            + ['barr_%s_K' % letter for letter in 'wxyz'] \
            + ['barr_%s_antiK' % letter for letter in 'wxyz']:
        mceq_params.append(Param(name=one_name, value=0.*ureg.dimensionless,
                                 prior=None, range=[-1., 1.]*ureg.dimensionless,
                                 is_fixed=one_name not in free_flux))
    mceq_params.append(Param(name='delta_index', value=0.*ureg.dimensionless, prior=None,
                             range=[-0.5, 0.5]*ureg.dimensionless, is_fixed=False))
    # A non-zero pion ratio tests the pi- chain factor
    mceq_params.append(Param(name='pion_ratio', value=0.1*ureg.dimensionless, prior=None,
                             range=[-0.5, 0.5]*ureg.dimensionless, is_fixed=True))
    mceq_params.append(Param(name='energy_pivot', value=25.*ureg.GeV, prior=None,
                             range=None, is_fixed=True))
    flux_config = OrderedDict()
    flux_config['params'] = ParamSelector(regular_params=ParamSet(mceq_params))
    flux_config['calc_mode'] = 'events'
    flux_config['table_file'] = ('flux/MCEq_flux_gradient_splines_2212_'
                                 'GlobalSplineFitBeta_SIBYLL23C.pckl.bz2')
    # Nominal flux from MCEq (a Honda nominal flux needs a flux.honda_ip
    # stage, which this pipeline does not have)
    flux_config['use_honda_nominal_flux'] = False
    flux_config['use_relative_gradients'] = True
    new_config = OrderedDict()
    for key, value in config.items():
        if key == ('flux', 'barr_simple'):
            new_config[('flux', 'mceq_barr')] = flux_config
        else:
            new_config[key] = value

    hypo_maker = DistributionMaker([new_config])
    data_dist = hypo_maker.get_outputs(return_sum=True)

    # Point away from the truth, inside the ranges
    x_truth = np.array(hypo_maker.params.free._rescaled_values, dtype=np.float64)  # pylint: disable=protected-access
    shift = np.where(np.arange(x_truth.size) % 2 == 0, 0.04, -0.03)
    x = np.clip(x_truth + shift, 0.05, 0.95)

    gradient = AnalyticGradient()
    analytic = gradient(x, hypo_maker, data_dist, ['llh'])
    assert np.all(np.isfinite(analytic)), analytic
    _, analytic_names = gradient.analytic_plan(hypo_maker)
    assert {'delta_index', 'barr_g_Pi', 'barr_w_K', 'aeff_scale'} <= analytic_names

    # Central differences of the full loss
    observed = _flat_sum(data_dist)
    single_precision = FTYPE != np.float64
    step = 1e-3 if single_precision else 1e-5
    rel_tol = 2e-2 if single_precision else 1e-4
    for i, one_name in enumerate(hypo_maker.params.free.names):
        up = x.copy()
        down = x.copy()
        up[i] += step
        down[i] -= step
        hypo_maker._set_rescaled_free_params(up)  # pylint: disable=protected-access
        value_up = gradient.loss(hypo_maker, observed, 'llh')
        hypo_maker._set_rescaled_free_params(down)  # pylint: disable=protected-access
        value_down = gradient.loss(hypo_maker, observed, 'llh')
        numerical = (value_up - value_down) / (2. * step)
        rel_diff = abs(analytic[i] - numerical) / max(abs(numerical), 1e-6)
        logging.info('%-12s analytic %+.6e  numerical %+.6e  rel diff %.1e',
                     one_name, analytic[i], numerical, rel_diff)
        assert rel_diff < rel_tol, f'{one_name}: {analytic[i]} vs {numerical}'

    # MIGRAD through Analysis, with and without the analytic gradient, from
    # the nominal point to Asimov data made at a shifted truth: same minimum
    from pisa.analysis.analysis import Analysis
    hypo_maker._set_rescaled_free_params(np.clip(x_truth - 0.5 * shift, 0.05, 0.95))  # pylint: disable=protected-access
    fit_data_dist = hypo_maker.get_outputs(return_sum=True)
    fit_results = {}
    for gradient_option in [None, 'analytic']:
        hypo_maker.params.reset_free()
        method_kwargs = {'tol': 1e-3}
        if gradient_option is not None:
            method_kwargs['gradient'] = gradient_option
        fit_results[gradient_option] = Analysis().fit_recursively(
            data_dist=fit_data_dist, hypo_maker=hypo_maker, metric='llh',
            external_priors_penalty=None, method='iminuit',
            method_kwargs=method_kwargs, local_fit_kwargs=None,
        )
    for gradient_option, one_result in fit_results.items():
        logging.info('gradient %s: llh %.3e after %d template evaluations', gradient_option,
                     one_result.metric_val, one_result.num_distributions_generated)
    metric_tol = 1e-2 if single_precision else 1e-4
    assert abs(fit_results['analytic'].metric_val - fit_results[None].metric_val) < metric_tol
    for one_name in hypo_maker.params.free.names:
        value_numerical = fit_results[None].params[one_name].value
        value_analytic = fit_results['analytic'].params[one_name].value
        width = hypo_maker.params[one_name].range[1] - hypo_maker.params[one_name].range[0]
        assert abs((value_analytic - value_numerical) / width) < 1e-2, one_name
    logging.info('<< PASS : test_AnalyticGradient >>')


if __name__ == '__main__':
    from pisa.utils.log import set_verbosity
    set_verbosity(1)
    test_AnalyticGradient()
