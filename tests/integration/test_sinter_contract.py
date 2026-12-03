"""Integration tests for sinter.Decoder, sinter.Sampler, decode_via_files, and Windows spawn."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import sinter
import stim

from hyperdem import HyperDemDecoder, HyperDemSoftSampler


@pytest.mark.integration
def test_decoder_pickle_and_decode_via_files_equivalence(
    tmp_path: Path,
    rsc_d3_artifact: Path,
    rsc_d3_circuit: stim.Circuit,
) -> None:
    decoder = HyperDemDecoder(artifact_dir=str(rsc_d3_artifact), device="cpu")
    restored = pickle.loads(pickle.dumps(decoder))  # noqa: S301
    assert restored == decoder

    dem = rsc_d3_circuit.detector_error_model(decompose_errors=False)
    compiled = restored.compile_decoder_for_dem(dem=dem)

    sampler = rsc_d3_circuit.compile_detector_sampler(seed=99)
    dets_packed, _ = sampler.sample(shots=64, separate_observables=True, bit_packed=True)
    # Include explicit all-zero shot to verify zero-syndrome short-circuit
    dets_packed[0, :] = 0
    preds_mem = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=dets_packed)
    assert preds_mem[0, 0] == 0

    dem_path = tmp_path / "model.dem"
    in_path = tmp_path / "dets.b8"
    out_path = tmp_path / "obs.b8"
    dem_path.write_text(str(dem), encoding="utf-8")
    in_path.write_bytes(np.ascontiguousarray(dets_packed, dtype=np.uint8).tobytes())

    restored.decode_via_files(
        num_shots=64,
        num_dets=dem.num_detectors,
        num_obs=dem.num_observables,
        dem_path=dem_path,
        dets_b8_in_path=in_path,
        obs_predictions_b8_out_path=out_path,
        tmp_dir=tmp_path,
    )
    preds_file = stim.read_shot_data_file(
        path=out_path,
        format="b8",
        num_observables=dem.num_observables,
        bit_packed=True,
    )
    np.testing.assert_array_equal(preds_file, preds_mem)


@pytest.mark.integration
@pytest.mark.parametrize("num_workers", [1, 2])
def test_sinter_collect_spawn_workers(
    num_workers: int,
    rsc_d3_artifact: Path,
    rsc_d3_circuit: stim.Circuit,
) -> None:
    decoder = HyperDemDecoder(artifact_dir=str(rsc_d3_artifact), device="cpu", batch_size=32)
    task = sinter.Task(
        circuit=rsc_d3_circuit,
        decoder="hyperdem",
        json_metadata={"d": 3, "p": 0.005},
    )
    stats = sinter.collect(
        num_workers=num_workers,
        tasks=[task],
        max_shots=128,
        custom_decoders={"hyperdem": decoder},
    )
    assert len(stats) == 1
    assert stats[0].shots >= 128
    assert stats[0].discards == 0


@pytest.mark.integration
def test_sinter_soft_sampler_discards_and_custom_counts(
    rsc_d3_artifact: Path,
    rsc_d3_circuit: stim.Circuit,
) -> None:
    # PriorBaselineDecoder bias=-5 -> confidence ~5 on trivial shots; threshold=6 triggers discards
    soft_sampler = HyperDemSoftSampler(
        artifact_dir=str(rsc_d3_artifact),
        confidence_threshold=6.0,
        device="cpu",
        num_confidence_bins=5,
    )
    task = sinter.Task(
        circuit=rsc_d3_circuit,
        decoder="hyperdem_soft",
        json_metadata={"d": 3, "mode": "soft"},
    )
    # In-process compiled sampler verification
    inproc = soft_sampler.compiled_sampler_for_task(task).sample(64)
    assert inproc.shots == 64
    assert inproc.discards > 0

    # End-to-end sinter.collect spawn verification
    stats = sinter.collect(
        num_workers=1,
        tasks=[task],
        max_shots=128,
        custom_decoders={"hyperdem_soft": soft_sampler},
    )
    assert len(stats) == 1
    assert stats[0].shots >= 128
    assert stats[0].discards > 0
    assert (
        sum(v for k, v in stats[0].custom_counts.items() if k.startswith("N_b")) == stats[0].shots
    )
