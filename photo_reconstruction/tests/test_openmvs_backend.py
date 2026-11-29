"""Unit tests for the optional COLMAP + OpenMVS backend."""

from pathlib import Path

import pytest

from photo_reconstruction.openmvs_backend import OpenMVSBackend


def test_colmap_camera_mode_shares_calibration_for_consistent_lens_sets():
    from photo_reconstruction.openmvs_backend import resolve_colmap_camera_mode

    mode = resolve_colmap_camera_mode({
        "camera": {"mixed_lenses_detected": False, "warnings": []}
    })

    assert mode["single_camera"] == "1"
    assert mode["single_camera_per_image"] == "0"
    assert mode["strategy"] == "shared_camera"


def test_colmap_camera_mode_separates_mixed_lens_calibrations():
    from photo_reconstruction.openmvs_backend import resolve_colmap_camera_mode

    mode = resolve_colmap_camera_mode({
        "camera": {
            "mixed_lenses_detected": True,
            "warnings": ["Mixed camera lenses detected across session."],
        }
    })

    assert mode["single_camera"] == "0"
    assert mode["single_camera_per_image"] == "1"
    assert mode["strategy"] == "per_image_camera"
    assert "Mixed camera lenses" in mode["reason"]


def test_colmap_camera_mode_separates_different_image_resolutions():
    from photo_reconstruction.openmvs_backend import resolve_colmap_camera_mode

    mode = resolve_colmap_camera_mode({
        "camera": {"mixed_lenses_detected": False, "warnings": []},
        "image_dimensions": {
            "dimensions": [
                {"width": 4032, "height": 3024},
                {"width": 1920, "height": 1080},
            ]
        },
    })

    assert mode["single_camera"] == "0"
    assert mode["single_camera_per_image"] == "1"
    assert mode["strategy"] == "per_image_camera"
    assert "Different image dimensions" in mode["reason"]


def test_openmvs_requires_six_photos_before_tool_lookup(tmp_path: Path) -> None:
    backend = OpenMVSBackend(
        openmvs_dir=tmp_path,
        colmap_bin=str(tmp_path / "missing-colmap"),
    )
    photos = [tmp_path / f"photo_{index}.jpg" for index in range(5)]

    with pytest.raises(ValueError, match="at least 6 overlapping photographs"):
        backend.run(photos, session_dir=tmp_path)


def test_openmvs_reports_missing_colmap_for_valid_photo_count(tmp_path: Path) -> None:
    backend = OpenMVSBackend(
        openmvs_dir=tmp_path,
        colmap_bin=str(tmp_path / "missing-colmap"),
    )
    photos = [tmp_path / f"photo_{index}.jpg" for index in range(6)]

    with pytest.raises(FileNotFoundError, match="COLMAP executable not found"):
        backend.run(photos, session_dir=tmp_path)


def test_openmvs_resolves_executable_from_configured_directory(tmp_path: Path) -> None:
    binary = tmp_path / "DensifyPointCloud"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)

    backend = OpenMVSBackend(openmvs_dir=tmp_path)
    assert backend._binary("DensifyPointCloud") == str(binary)

def test_openmvs_registration_summary_reports_registered_and_failed_uploads(tmp_path: Path):
    from photo_reconstruction.openmvs_backend import _colmap_registration_summary

    images_txt = tmp_path / "images.txt"
    images_txt.write_text(
        "1 1 0 0 0 0 0 0 1 photo_01.jpg\n"
        "1 2 3 4 5 6 7 8 9 10\n"
        "2 1 0 0 0 0 0 0 1 photo_02.jpg\n"
        "1 2 3 4 5 6 7 8 9 10\n",
        encoding="utf-8",
    )
    points3d_txt = tmp_path / "points3D.txt"
    points3d_txt.write_text(
        "1 0 0 1 255 0 0 0.2 1 0 2 1\n"
        "2 0 1 1 0 255 0 0.4 1 1 2 2\n",
        encoding="utf-8",
    )

    summary = _colmap_registration_summary(
        images_txt,
        [
            tmp_path / "photo_01.jpg",
            tmp_path / "photo_02.jpg",
            tmp_path / "photo_03.jpg",
        ],
        points3d_txt,
    )

    assert summary["uploaded_count"] == 3
    assert summary["registered_count"] == 2
    assert summary["failed_images"] == ["photo_03.jpg"]
    assert summary["sparse_point_count"] == 2
    assert summary["mean_reprojection_error_px"] == 0.3
    assert summary["registration_completeness_percentage"] == 66.7
    assert summary["camera_overlap"]["component_count"] == 2
    assert summary["camera_overlap"]["supported_pair_count"] == 0
    assert summary["camera_overlap"]["warnings"]

def test_openmvs_camera_graph_connects_views_with_fifteen_shared_tracks(tmp_path: Path):
    from photo_reconstruction.openmvs_backend import _colmap_registration_summary

    images_txt = tmp_path / "images.txt"
    images_txt.write_text(
        "1 1 0 0 0 0 0 0 1 photo_01.jpg\n"
        "1 2 3 4 5 6 7 8 9 10\n"
        "2 1 0 0 0 0 0 0 1 photo_02.jpg\n"
        "1 2 3 4 5 6 7 8 9 10\n",
        encoding="utf-8",
    )
    points3d_txt = tmp_path / "points3D.txt"
    points3d_txt.write_text(
        "".join(
            f"{index} 0 0 1 255 0 0 0.2 1 {index} 2 {index}\n"
            for index in range(1, 16)
        ),
        encoding="utf-8",
    )

    summary = _colmap_registration_summary(
        images_txt,
        [tmp_path / "photo_01.jpg", tmp_path / "photo_02.jpg"],
        points3d_txt,
    )

    overlap = summary["camera_overlap"]
    assert overlap["component_count"] == 1
    assert overlap["supported_pair_count"] == 1
    assert overlap["supported_pairs"][0]["shared_3d_tracks"] == 15
    assert overlap["warnings"] == []


def test_colmap_cli_uses_current_feature_extraction_option_groups():
    from photo_reconstruction.openmvs_backend import _colmap_feature_extraction_options

    options = _colmap_feature_extraction_options(max_image_size=1600, max_num_features=2500)

    assert options == [
        "--SiftExtraction.max_image_size", "1600",
        "--SiftExtraction.max_num_features", "2500",
        "--SiftExtraction.use_gpu", "0",
        "--SiftExtraction.estimate_affine_shape", "1",
        "--SiftExtraction.domain_size_pooling", "1",
    ]
    assert "--SiftExtraction.max_image_size" in options
    assert "--SiftExtraction.use_gpu" in options


def test_colmap_cli_uses_current_feature_matching_option_group():
    from photo_reconstruction.openmvs_backend import _colmap_feature_matching_options

    assert _colmap_feature_matching_options() == [
        "--SiftMatching.use_gpu", "0",
        "--SiftMatching.guided_matching", "1",
    ]



def test_colmap_feature_extraction_uses_robust_sift_options():
    from photo_reconstruction.openmvs_backend import _colmap_feature_extraction_options

    options = _colmap_feature_extraction_options(max_image_size=1600, max_num_features=6000)
    pairs = dict(zip(options[0::2], options[1::2]))

    assert pairs["--SiftExtraction.max_image_size"] == "1600"
    assert pairs["--SiftExtraction.max_num_features"] == "6000"
    assert pairs["--SiftExtraction.estimate_affine_shape"] == "1"
    assert pairs["--SiftExtraction.domain_size_pooling"] == "1"
    assert pairs["--SiftExtraction.use_gpu"] == "0"
    assert "--SiftExtraction.max_image_size" in options


def test_colmap_matching_uses_geometry_guided_sift_matching():
    from photo_reconstruction.openmvs_backend import _colmap_feature_matching_options

    options = _colmap_feature_matching_options()
    pairs = dict(zip(options[0::2], options[1::2]))

    assert pairs["--SiftMatching.use_gpu"] == "0"
    assert pairs["--SiftMatching.guided_matching"] == "1"


def test_quality_fusion_requires_three_supporting_views_but_draft_allows_two():
    from photo_reconstruction.openmvs_backend import _openmvs_fusion_minimum_views

    assert _openmvs_fusion_minimum_views("standard") == 3
    assert _openmvs_fusion_minimum_views("high") == 3
    assert _openmvs_fusion_minimum_views("maximum") == 3
    assert _openmvs_fusion_minimum_views("draft") == 2
    assert _openmvs_fusion_minimum_views("quick") == 2


def test_standard_profile_reduces_dense_solve_cost_and_keeps_quality_gates():
    from photo_reconstruction.openmvs_backend import (
        _openmvs_fusion_minimum_views,
        _openmvs_point_cloud_filter_threshold,
        _openmvs_standard_profile,
    )

    profile = _openmvs_standard_profile()
    assert profile == {
        "feature_size": 6000,
        "max_image_size": 1440,
        "max_resolution": 1400,
        "resolution_level": 0,
        "dense_views": 4,
        "dense_iterations": 2,
        "geometric_iterations": 2,
        "min_dense_resolution": 560,
        "sub_resolution_levels": 1,
        "postprocess_dmaps": 2,
    }
    # Keep multi-view support and the camera-visibility cleanup in Standard.
    assert _openmvs_fusion_minimum_views("standard") == 3
    assert _openmvs_point_cloud_filter_threshold("standard") == -20


def test_sparse_quality_gate_accepts_sufficient_connected_camera_graph():
    from photo_reconstruction.openmvs_backend import _validate_sparse_model_for_dense

    _validate_sparse_model_for_dense(
        {
            "registered_count": 4,
            "failed_images": ["photo_05.jpg", "photo_06.jpg"],
            "camera_overlap": {
                "available": True,
                "status": "connected",
                "components": [["photo_01.jpg", "photo_02.jpg", "photo_03.jpg", "photo_04.jpg"]],
            },
        },
        uploaded_count=6,
    )


def test_sparse_quality_gate_blocks_low_registration_completeness():
    from photo_reconstruction.openmvs_backend import _validate_sparse_model_for_dense

    with pytest.raises(RuntimeError, match="too incomplete for dense MVS"):
        _validate_sparse_model_for_dense(
            {
                "registered_count": 3,
                "failed_images": ["photo_04.jpg", "photo_05.jpg", "photo_06.jpg"],
                "camera_overlap": {
                    "available": True,
                    "status": "connected",
                    "components": [["photo_01.jpg", "photo_02.jpg", "photo_03.jpg"]],
                },
            },
            uploaded_count=6,
        )


def test_sparse_quality_gate_blocks_disconnected_registered_cameras():
    from photo_reconstruction.openmvs_backend import _validate_sparse_model_for_dense

    with pytest.raises(RuntimeError, match="connected co-visibility graph"):
        _validate_sparse_model_for_dense(
            {
                "registered_count": 6,
                "failed_images": [],
                "camera_overlap": {
                    "available": True,
                    "status": "disconnected",
                    "components": [
                        ["photo_01.jpg", "photo_02.jpg", "photo_03.jpg"],
                        ["photo_04.jpg", "photo_05.jpg", "photo_06.jpg"],
                    ],
                },
            },
            uploaded_count=6,
        )


def test_sparse_quality_gate_blocks_missing_track_overlap_evidence():
    from photo_reconstruction.openmvs_backend import _validate_sparse_model_for_dense

    with pytest.raises(RuntimeError, match="connected co-visibility graph"):
        _validate_sparse_model_for_dense(
            {
                "registered_count": 6,
                "failed_images": [],
                "camera_overlap": {"available": False, "status": "unavailable"},
            },
            uploaded_count=6,
        )


def test_visibility_filter_is_enabled_for_quality_presets_and_skipped_for_drafts():
    from photo_reconstruction.openmvs_backend import _openmvs_point_cloud_filter_threshold

    assert _openmvs_point_cloud_filter_threshold("standard") == -20
    assert _openmvs_point_cloud_filter_threshold("high") == -20
    assert _openmvs_point_cloud_filter_threshold("maximum") == -20
    assert _openmvs_point_cloud_filter_threshold("draft") is None
    assert _openmvs_point_cloud_filter_threshold("quick") is None


def test_ply_vertex_count_reads_header_without_loading_point_data(tmp_path: Path):
    from photo_reconstruction.openmvs_backend import _ply_vertex_count

    ply = tmp_path / "sample.ply"
    ply.write_bytes(
        b"ply\n"
        b"format binary_little_endian 1.0\n"
        b"element vertex 12345\n"
        b"property float x\n"
        b"property float y\n"
        b"property float z\n"
        b"end_header\n"
    )

    assert _ply_vertex_count(ply) == 12345


def test_ply_vertex_count_returns_none_for_invalid_header(tmp_path: Path):
    from photo_reconstruction.openmvs_backend import _ply_vertex_count

    ply = tmp_path / "invalid.ply"
    ply.write_text("not a PLY file\n", encoding="utf-8")

    assert _ply_vertex_count(ply) is None


def test_fast_preview_disables_expensive_quality_only_stages():
    from photo_reconstruction.openmvs_backend import (
        _colmap_feature_extraction_options,
        _colmap_feature_matching_options,
        _openmvs_fusion_minimum_views,
        _openmvs_point_cloud_filter_threshold,
    )

    fast_extract = _colmap_feature_extraction_options(
        800, 1500, robust_sift=False, num_threads=2
    )
    fast_match = _colmap_feature_matching_options(
        guided_matching=False, num_threads=2
    )

    extract_pairs = dict(zip(fast_extract[0::2], fast_extract[1::2]))
    match_pairs = dict(zip(fast_match[0::2], fast_match[1::2]))
    assert extract_pairs["--SiftExtraction.max_image_size"] == "800"
    assert extract_pairs["--SiftExtraction.max_num_features"] == "1500"
    assert extract_pairs["--SiftExtraction.num_threads"] == "2"
    assert "--SiftExtraction.estimate_affine_shape" not in fast_extract
    assert "--SiftExtraction.domain_size_pooling" not in fast_extract
    assert match_pairs["--SiftMatching.num_threads"] == "2"
    assert "--SiftMatching.guided_matching" not in fast_match
    assert _openmvs_fusion_minimum_views("fast") == 2
    assert _openmvs_point_cloud_filter_threshold("fast") is None



def test_mesh_refinement_is_skipped_only_for_apple_silicon_high():
    from photo_reconstruction.openmvs_backend import _should_run_mesh_refinement

    assert _should_run_mesh_refinement("high", apple_silicon=True) is False
    assert _should_run_mesh_refinement("high", apple_silicon=False) is True
    assert _should_run_mesh_refinement("standard", apple_silicon=True) is True
    assert _should_run_mesh_refinement("fast", apple_silicon=True) is True
    assert _should_run_mesh_refinement("maximum", apple_silicon=True) is True


def test_dense_input_uses_largest_connected_model(tmp_path, monkeypatch):
    import shutil

    images = [tmp_path / f"{i}.jpg" for i in range(7)]
    sparse = tmp_path / "sparse"
    for number, count in enumerate([5, 6, 7]):
        model = sparse / str(number)
        model.mkdir(parents=True)
        poses = [f"{i+1} 1 0 0 0 0 0 0 1 {p.name}\n\n" for i, p in enumerate(images[:count])]
        (model / "images.txt").write_text("".join(poses))
        # The final model contains all poses, but its last camera has no shared tracks.
        track = " ".join(f"{i+1} 0" for i in range(min(count, 6)))
        (model / "points3D.txt").write_text(
            "".join(f"{i} 0 0 2 255 255 255 0.3 {track}\n" for i in range(1, 21))
        )

    def convert(command, *args):
        src = Path(command[command.index("--input_path")+1])
        dest = Path(command[command.index("--output_path")+1])
        for item in src.iterdir():
            shutil.copy2(item, dest / item.name)

    backend = OpenMVSBackend()
    monkeypatch.setattr(backend, "_run", convert)
    text_dir = tmp_path / "sparse_text"
    chosen, summary = backend._select_sparse_model(
        "colmap", sparse, text_dir, images, tmp_path / "pipeline.log", None
    )
    assert chosen == sparse / "1"
    assert summary["registered_count"] == 6
    assert (text_dir / "images.txt").read_bytes() == (chosen / "images.txt").read_bytes()
    assert (text_dir / "selected_model.txt").read_text() == chosen.name
