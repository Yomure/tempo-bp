# (C) Copyright IBM 2025
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

from __future__ import annotations

import pathlib

import numpy as np
from sinter import CompiledDecoder, Decoder
import stim

import relay_bp

from .check_matrices import CheckMatrices


class SinterCompiledDecoder_BP(CompiledDecoder):
    def __init__(
        self,
        observable_decoder: relay_bp.ObservableDecoderRunner,
        check_matrices: CheckMatrices,
        parallel: bool = False,
        show_progress: bool = False,
        leave_progress_bar_on_finish: bool = False,
    ):
        self.observable_decoder = observable_decoder
        self.parallel = parallel
        self.check_matrices = check_matrices
        self.show_progress = show_progress
        self.leave_progress_bar_on_finish = leave_progress_bar_on_finish
        self._next_shot_offset = 0

    def _decode_observables(self, syndromes: np.ndarray) -> np.ndarray:
        """Decode a Sinter batch with monotonically indexed, partition-stable shot ids."""
        shot_count = int(syndromes.shape[0])
        next_shot_offset = self._next_shot_offset + shot_count
        if next_shot_offset > 2**64:
            raise OverflowError("Sinter shot index exceeds u64")
        if shot_count == 0:
            return np.empty(
                (0, self.check_matrices.observables_matrix.shape[0]),
                dtype=np.uint8,
            )
        detailed = self.observable_decoder.decode_observables_detailed_batch(
            syndromes,
            parallel=self.parallel,
            progress_bar=self.show_progress,
            leave_progress_bar_on_finish=self.leave_progress_bar_on_finish,
            shot_offset=self._next_shot_offset,
        )
        if len(detailed) != shot_count:
            raise RuntimeError("decoder returned the wrong number of Sinter results")
        predictions = np.asarray(
            [np.asarray(result.observables, dtype=np.uint8) for result in detailed],
            dtype=np.uint8,
        )
        self._next_shot_offset = next_shot_offset
        return predictions

    def decode_shots_bit_packed(
        self,
        *,
        bit_packed_detection_event_data: "np.ndarray",
    ) -> "np.ndarray":
        num_detectors = self.check_matrices.check_matrix.shape[0]
        syndromes = np.unpackbits(
            bit_packed_detection_event_data,
            bitorder="little",
            axis=1,
            count=num_detectors,
        ).astype(np.uint8)

        if self.check_matrices.syndrome_bias is not None:
            syndromes = (syndromes + self.check_matrices.syndrome_bias) % 2

        predictions = self._decode_observables(syndromes)

        if self.check_matrices.observables_bias is not None:
            predictions = (predictions + self.check_matrices.observables_bias) % 2

        return np.packbits(predictions, axis=1, bitorder="little")


class SinterDecoder_BaseBP(Decoder):
    def __init__(
        self,
        parallel: bool = False,
        decomposed_hyperedges: bool | None = None,
        prune_decided_errors: bool = True,
        threshold: float = 0.0,
        show_progress: bool = False,
        leave_progress_bar_on_finish: bool = False,
    ):
        self.parallel = parallel
        self.decomposed_hyperedges = decomposed_hyperedges
        self.prune_decided_errors = prune_decided_errors
        self.threshold = threshold
        self.show_progress = show_progress
        self.leave_progress_bar_on_finish = leave_progress_bar_on_finish

    def build_observable_decoder(
        self,
        check_matrices: CheckMatrices,
    ) -> relay_bp.ObservableDecoderRunner:
        raise NotImplementedError

    def compile_decoder_for_dem(
        self,
        *,
        dem: stim.DetectorErrorModel,
    ) -> CompiledDecoder:
        check_matrices = CheckMatrices.from_dem(
            dem,
            decomposed_hyperedges=self.decomposed_hyperedges,
            prune_decided_errors=self.prune_decided_errors,
            threshold=self.threshold,
        )
        return SinterCompiledDecoder_BP(
            self.build_observable_decoder(check_matrices),
            check_matrices=check_matrices,
            parallel=self.parallel,
            show_progress=self.show_progress,
            leave_progress_bar_on_finish=self.leave_progress_bar_on_finish,
        )

    def decode_via_files(
        self,
        *,
        num_shots: int,
        num_dets: int,
        num_obs: int,
        dem_path: pathlib.Path,
        dets_b8_in_path: pathlib.Path,
        obs_predictions_b8_out_path: pathlib.Path,
        tmp_dir: pathlib.Path,
    ) -> None:
        dem = stim.DetectorErrorModel.from_file(dem_path)
        check_matrices = CheckMatrices.from_dem(
            dem,
            decomposed_hyperedges=self.decomposed_hyperedges,
            prune_decided_errors=self.prune_decided_errors,
            threshold=self.threshold,
        )
        observable_decoder = self.build_observable_decoder(check_matrices)

        syndromes = stim.read_shot_data_file(
            path=dets_b8_in_path,
            format="b8",
            num_detectors=dem.num_detectors,
            bit_packed=False,
        ).astype(np.uint8)
        if check_matrices.syndrome_bias is not None:
            syndromes = (syndromes + check_matrices.syndrome_bias) % 2

        compiled_decoder = SinterCompiledDecoder_BP(
            observable_decoder,
            check_matrices=check_matrices,
            parallel=self.parallel,
            show_progress=self.show_progress,
            leave_progress_bar_on_finish=self.leave_progress_bar_on_finish,
        )
        predictions = compiled_decoder._decode_observables(syndromes)
        if check_matrices.observables_bias is not None:
            predictions = (predictions + check_matrices.observables_bias) % 2

        stim.write_shot_data_file(
            data=np.packbits(predictions, axis=1, bitorder="little"),
            path=obs_predictions_b8_out_path,
            format="b8",
            num_observables=dem.num_observables,
        )


class SinterDecoder_RelayBP(SinterDecoder_BaseBP):
    def __init__(
        self,
        alpha: float | None = 1.0,
        gamma0: float = 0.15,
        pre_iter: int = 80,
        num_sets: int = 300,
        set_max_iter: int = 60,
        gamma_dist_interval: tuple[float, float] = (
            -0.22628432386414646,
            0.6216020925981884,
        ),
        explicit_gammas: np.ndarray | None = None,
        stop_nconv: int = 5,
        stopping_criterion: str = "nconv",
        logging: bool = False,
        logging_path: str = "tmp/relay_logging.out",
        seed: int = 0,
        parallel: bool = False,
        decomposed_hyperedges: bool | None = None,
        prune_decided_errors: bool = True,
        threshold: float = 0.0,
        show_progress: bool = False,
        leave_progress_bar_on_finish: bool = False,
    ):
        self.alpha = alpha
        self.gamma0 = gamma0
        self.pre_iter = pre_iter
        self.num_sets = num_sets
        self.set_max_iter = set_max_iter
        self.gamma_dist_interval = tuple(gamma_dist_interval)
        self.explicit_gammas = explicit_gammas
        self.stop_nconv = stop_nconv
        self.stopping_criterion = stopping_criterion
        self.logging = logging
        self.logging_path = logging_path
        self.seed = seed
        super().__init__(
            parallel=parallel,
            decomposed_hyperedges=decomposed_hyperedges,
            prune_decided_errors=prune_decided_errors,
            threshold=threshold,
            show_progress=show_progress,
            leave_progress_bar_on_finish=leave_progress_bar_on_finish,
        )

    def build_observable_decoder(
        self,
        check_matrices: CheckMatrices,
    ) -> relay_bp.ObservableDecoderRunner:
        decoder = relay_bp.RelayDecoderF64(
            check_matrices.check_matrix,
            error_priors=check_matrices.error_priors,
            alpha=self.alpha,
            gamma0=self.gamma0,
            pre_iter=self.pre_iter,
            num_sets=self.num_sets,
            set_max_iter=self.set_max_iter,
            gamma_dist_interval=self.gamma_dist_interval,
            explicit_gammas=self.explicit_gammas,
            stop_nconv=self.stop_nconv,
            stopping_criterion=self.stopping_criterion,
            logging=self.logging,
            logging_path=self.logging_path,
            seed=self.seed,
        )
        return relay_bp.ObservableDecoderRunner(
            decoder,
            check_matrices.observables_matrix,
            include_decode_result=False,
        )


class SinterDecoder_MemBP(SinterDecoder_BaseBP):
    def __init__(
        self,
        max_iter: int = 100,
        alpha: float | None = None,
        gamma0: float = 0.1,
        parallel: bool = False,
        decomposed_hyperedges: bool | None = None,
        prune_decided_errors: bool = True,
        threshold: float = 0.0,
        show_progress: bool = False,
        leave_progress_bar_on_finish: bool = False,
    ):
        self.max_iter = max_iter
        self.alpha = alpha
        self.gamma0 = gamma0
        super().__init__(
            parallel=parallel,
            decomposed_hyperedges=decomposed_hyperedges,
            prune_decided_errors=prune_decided_errors,
            threshold=threshold,
            show_progress=show_progress,
            leave_progress_bar_on_finish=leave_progress_bar_on_finish,
        )

    def build_observable_decoder(
        self,
        check_matrices: CheckMatrices,
    ) -> relay_bp.ObservableDecoderRunner:
        decoder = relay_bp.MinSumBPDecoderF64(
            check_matrices.check_matrix,
            error_priors=check_matrices.error_priors,
            max_iter=self.max_iter,
            alpha=self.alpha,
            gamma0=self.gamma0,
        )
        return relay_bp.ObservableDecoderRunner(
            decoder,
            check_matrices.observables_matrix,
            include_decode_result=False,
        )


class SinterDecoder_MSLBP(SinterDecoder_BaseBP):
    def __init__(
        self,
        max_iter: int = 100,
        alpha: float | None = None,
        parallel: bool = False,
        decomposed_hyperedges: bool | None = None,
        prune_decided_errors: bool = True,
        threshold: float = 0.0,
        show_progress: bool = False,
        leave_progress_bar_on_finish: bool = False,
    ):
        self.max_iter = max_iter
        self.alpha = alpha
        super().__init__(
            parallel=parallel,
            decomposed_hyperedges=decomposed_hyperedges,
            prune_decided_errors=prune_decided_errors,
            threshold=threshold,
            show_progress=show_progress,
            leave_progress_bar_on_finish=leave_progress_bar_on_finish,
        )

    def build_observable_decoder(
        self,
        check_matrices: CheckMatrices,
    ) -> relay_bp.ObservableDecoderRunner:
        decoder = relay_bp.MinSumBPDecoderF64(
            check_matrices.check_matrix,
            error_priors=check_matrices.error_priors,
            max_iter=self.max_iter,
            alpha=self.alpha,
            gamma0=None,
        )
        return relay_bp.ObservableDecoderRunner(
            decoder,
            check_matrices.observables_matrix,
            include_decode_result=False,
        )


class SinterDecoder_SGAMBP(SinterDecoder_BaseBP):
    """Sinter adapter for BP-warm-started standalone SGAM."""

    def __init__(
        self,
        max_iter: int = 3_000,
        alpha: float | None = 1.0,
        adaptive_gamma_gamma_min: float = -0.296368677642675,
        adaptive_gamma_gamma_max: float = 1.0723607199103,
        adaptive_gamma_initial_gamma_min: float = -0.22628432386414646,
        adaptive_gamma_initial_gamma_max: float = 0.6216020925981884,
        adaptive_gamma_seed: int = 0,
        adaptive_gamma_kappa0: float = 0.3889158850651435,
        adaptive_gamma_confidence_temperature: float = 4.336413650468335,
        adaptive_gamma_beta: float = 1.0,
        adaptive_gamma_zeta: float = 0.02,
        adaptive_gamma_target_temperature: float = 2.7000129617108777,
        adaptive_gamma_denominator_delta: float = 0.0001,
        parallel: bool = False,
        decomposed_hyperedges: bool | None = None,
        prune_decided_errors: bool = True,
        threshold: float = 0.0,
        show_progress: bool = False,
        leave_progress_bar_on_finish: bool = False,
        sgam_pre_iter: int = 80,
        adaptive_gamma_update_interval: int = 1,
    ):
        self.max_iter = max_iter
        self.sgam_pre_iter = sgam_pre_iter
        self.alpha = alpha
        self.adaptive_gamma_config = {
            "adaptive_gamma_enabled": True,
            "adaptive_gamma_gamma_min": adaptive_gamma_gamma_min,
            "adaptive_gamma_gamma_max": adaptive_gamma_gamma_max,
            "adaptive_gamma_initial_gamma_min": adaptive_gamma_initial_gamma_min,
            "adaptive_gamma_initial_gamma_max": adaptive_gamma_initial_gamma_max,
            "adaptive_gamma_seed": adaptive_gamma_seed,
            "adaptive_gamma_kappa0": adaptive_gamma_kappa0,
            "adaptive_gamma_confidence_temperature": (
                adaptive_gamma_confidence_temperature
            ),
            "adaptive_gamma_beta": adaptive_gamma_beta,
            "adaptive_gamma_zeta": adaptive_gamma_zeta,
            "adaptive_gamma_target_temperature": adaptive_gamma_target_temperature,
            "adaptive_gamma_denominator_delta": adaptive_gamma_denominator_delta,
            "adaptive_gamma_update_interval": adaptive_gamma_update_interval,
        }
        super().__init__(
            parallel=parallel,
            decomposed_hyperedges=decomposed_hyperedges,
            prune_decided_errors=prune_decided_errors,
            threshold=threshold,
            show_progress=show_progress,
            leave_progress_bar_on_finish=leave_progress_bar_on_finish,
        )

    def build_observable_decoder(
        self,
        check_matrices: CheckMatrices,
    ) -> relay_bp.ObservableDecoderRunner:
        decoder = relay_bp.MinSumBPDecoderF64(
            check_matrices.check_matrix,
            error_priors=check_matrices.error_priors,
            max_iter=self.max_iter,
            sgam_pre_iter=self.sgam_pre_iter,
            alpha=self.alpha,
            **self.adaptive_gamma_config,
        )
        return relay_bp.ObservableDecoderRunner(
            decoder,
            check_matrices.observables_matrix,
            include_decode_result=False,
        )


# VERIFIED_MODULE: Sinter adapter and parameter routing for SGAM-in-Relay.
class SinterDecoder_SGAMRelayBP(SinterDecoder_BaseBP):
    """Sinter adapter for clean SGAM inside the official Relay outer loop."""

    def __init__(
        self,
        alpha: float = 1.0,
        pre_iter: int = 80,
        num_sets: int = 300,
        set_max_iter: int = 60,
        stop_nconv: int = 5,
        stopping_criterion: str = "nconv",
        adaptive_gamma_gamma_min: float = -0.296368677642675,
        adaptive_gamma_gamma_max: float = 1.0723607199103,
        adaptive_gamma_initial_gamma_min: float = -0.22628432386414646,
        adaptive_gamma_initial_gamma_max: float = 0.6216020925981884,
        adaptive_gamma_seed: int = 0,
        adaptive_gamma_kappa0: float = 0.3889158850651435,
        adaptive_gamma_confidence_temperature: float = 4.336413650468335,
        adaptive_gamma_beta: float = 1.0,
        adaptive_gamma_zeta: float = 0.02,
        adaptive_gamma_target_temperature: float = 2.7000129617108777,
        adaptive_gamma_denominator_delta: float = 0.0001,
        adaptive_gamma_update_interval: int = 1,
        parallel: bool = False,
        decomposed_hyperedges: bool | None = None,
        prune_decided_errors: bool = True,
        threshold: float = 0.0,
        show_progress: bool = False,
        leave_progress_bar_on_finish: bool = False,
    ):
        self.alpha = alpha
        self.pre_iter = pre_iter
        self.num_sets = num_sets
        self.set_max_iter = set_max_iter
        self.stop_nconv = stop_nconv
        self.stopping_criterion = stopping_criterion
        self.adaptive_gamma_config = {
            "adaptive_gamma_gamma_min": adaptive_gamma_gamma_min,
            "adaptive_gamma_gamma_max": adaptive_gamma_gamma_max,
            "adaptive_gamma_initial_gamma_min": adaptive_gamma_initial_gamma_min,
            "adaptive_gamma_initial_gamma_max": adaptive_gamma_initial_gamma_max,
            "adaptive_gamma_seed": adaptive_gamma_seed,
            "adaptive_gamma_kappa0": adaptive_gamma_kappa0,
            "adaptive_gamma_confidence_temperature": (
                adaptive_gamma_confidence_temperature
            ),
            "adaptive_gamma_beta": adaptive_gamma_beta,
            "adaptive_gamma_zeta": adaptive_gamma_zeta,
            "adaptive_gamma_target_temperature": adaptive_gamma_target_temperature,
            "adaptive_gamma_denominator_delta": adaptive_gamma_denominator_delta,
            "adaptive_gamma_update_interval": adaptive_gamma_update_interval,
        }
        super().__init__(
            parallel=parallel,
            decomposed_hyperedges=decomposed_hyperedges,
            prune_decided_errors=prune_decided_errors,
            threshold=threshold,
            show_progress=show_progress,
            leave_progress_bar_on_finish=leave_progress_bar_on_finish,
        )

    def build_observable_decoder(
        self,
        check_matrices: CheckMatrices,
    ) -> relay_bp.ObservableDecoderRunner:
        decoder = relay_bp.SgamRelayDecoderF64(
            check_matrices.check_matrix,
            error_priors=check_matrices.error_priors,
            alpha=self.alpha,
            pre_iter=self.pre_iter,
            num_sets=self.num_sets,
            set_max_iter=self.set_max_iter,
            stop_nconv=self.stop_nconv,
            stopping_criterion=self.stopping_criterion,
            **self.adaptive_gamma_config,
        )
        return relay_bp.ObservableDecoderRunner(
            decoder,
            check_matrices.observables_matrix,
            include_decode_result=False,
        )


def sinter_decoders(**decoder_kwargs: object) -> dict[str, Decoder]:
    """Build the supported Sinter decoder registry.

    Common BP options apply to each compatible decoder. Relay outer-loop options
    apply to Relay-BP and SGAM-Relay-BP where their meanings coincide. The
    standalone warm-start option is ``sgam_pre_iter``; gamma-controller options
    use their full ``adaptive_gamma_`` names. An explicit Relay ``seed`` or
    ``gamma_dist_interval`` is also applied to SGAM-Relay-BP, and conflicting
    explicit adaptive-gamma values are rejected. Removed experimental options
    are rejected instead of being ignored.
    """

    options = dict(decoder_kwargs)
    relay_seed_is_explicit = "seed" in options
    relay_interval_is_explicit = "gamma_dist_interval" in options
    adaptive_seed_is_explicit = "adaptive_gamma_seed" in options
    adaptive_min_is_explicit = "adaptive_gamma_initial_gamma_min" in options
    adaptive_max_is_explicit = "adaptive_gamma_initial_gamma_max" in options
    base_option_names = (
        "parallel",
        "decomposed_hyperedges",
        "prune_decided_errors",
        "threshold",
        "show_progress",
        "leave_progress_bar_on_finish",
    )
    base_config = {
        name: options.pop(name) for name in base_option_names if name in options
    }

    common_option_names = ("max_iter", "alpha", "gamma0")
    common_config = {
        name: options.pop(name) for name in common_option_names if name in options
    }

    relay_option_names = (
        "pre_iter",
        "num_sets",
        "set_max_iter",
        "gamma_dist_interval",
        "explicit_gammas",
        "stop_nconv",
        "stopping_criterion",
        "logging",
        "logging_path",
        "seed",
    )
    relay_config = {
        name: options.pop(name) for name in relay_option_names if name in options
    }

    sgam_option_names = (
        "sgam_pre_iter",
        "adaptive_gamma_gamma_min",
        "adaptive_gamma_gamma_max",
        "adaptive_gamma_initial_gamma_min",
        "adaptive_gamma_initial_gamma_max",
        "adaptive_gamma_seed",
        "adaptive_gamma_kappa0",
        "adaptive_gamma_confidence_temperature",
        "adaptive_gamma_beta",
        "adaptive_gamma_zeta",
        "adaptive_gamma_target_temperature",
        "adaptive_gamma_denominator_delta",
        "adaptive_gamma_update_interval",
    )
    sgam_config = {
        name: options.pop(name) for name in sgam_option_names if name in options
    }

    if options:
        unsupported = ", ".join(sorted(options))
        raise TypeError(f"Unsupported decoder options: {unsupported}")

    relay_config.update(base_config)
    for name in ("alpha", "gamma0"):
        if name in common_config:
            relay_config[name] = common_config[name]

    mem_config = dict(base_config)
    mem_config.update(common_config)

    msl_config = dict(base_config)
    for name in ("max_iter", "alpha"):
        if name in common_config:
            msl_config[name] = common_config[name]

    sgam_config.update(base_config)
    for name in ("max_iter", "alpha"):
        if name in common_config:
            sgam_config[name] = common_config[name]

    sgam_relay_config = dict(base_config)
    for name in (
        "pre_iter",
        "num_sets",
        "set_max_iter",
        "stop_nconv",
        "stopping_criterion",
    ):
        if name in relay_config:
            sgam_relay_config[name] = relay_config[name]
    if "alpha" in common_config:
        sgam_relay_config["alpha"] = common_config["alpha"]
    sgam_relay_config.update(
        {
            name: value
            for name, value in sgam_config.items()
            if name.startswith("adaptive_gamma_")
        }
    )
    if relay_seed_is_explicit:
        relay_seed = relay_config["seed"]
        if (
            adaptive_seed_is_explicit
            and sgam_relay_config["adaptive_gamma_seed"] != relay_seed
        ):
            raise ValueError(
                "seed and adaptive_gamma_seed must match for a paired Relay comparison"
            )
        sgam_relay_config["adaptive_gamma_seed"] = relay_seed
    if relay_interval_is_explicit:
        relay_gamma_min, relay_gamma_max = relay_config["gamma_dist_interval"]
        if (
            adaptive_min_is_explicit
            and sgam_relay_config["adaptive_gamma_initial_gamma_min"] != relay_gamma_min
        ):
            raise ValueError(
                "gamma_dist_interval[0] and adaptive_gamma_initial_gamma_min "
                "must match for a paired Relay comparison"
            )
        if (
            adaptive_max_is_explicit
            and sgam_relay_config["adaptive_gamma_initial_gamma_max"] != relay_gamma_max
        ):
            raise ValueError(
                "gamma_dist_interval[1] and adaptive_gamma_initial_gamma_max "
                "must match for a paired Relay comparison"
            )
        sgam_relay_config["adaptive_gamma_initial_gamma_min"] = relay_gamma_min
        sgam_relay_config["adaptive_gamma_initial_gamma_max"] = relay_gamma_max

    return {
        "relay-bp": SinterDecoder_RelayBP(**relay_config),
        "mem-bp": SinterDecoder_MemBP(**mem_config),
        "msl-bp": SinterDecoder_MSLBP(**msl_config),
        "sgam-bp": SinterDecoder_SGAMBP(**sgam_config),
        "sgam-relay-bp": SinterDecoder_SGAMRelayBP(**sgam_relay_config),
    }
