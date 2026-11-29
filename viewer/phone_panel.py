"""
viewer/phone_panel.py — Smartphone Photograph to 3D World GUI Panel (M7.3)
========================================================================

Provides an upload-first desktop workflow for:
  1. Multi-photo upload and file management (JPG, PNG, HEIC).
  2. Thumbnail preview and EXIF metadata inspector.
  3. Image quality diagnostics (blur, exposure, texture score).
  4. Automatic reconstruction-engine detection and balanced quality selection.
  5. Asynchronous photogrammetry execution with real-time progress tracking.
  6. Session management and instant 3D viewport scene loading.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import json
import os
import shutil
import threading
import uuid

from PySide6 import QtWidgets, QtCore, QtGui

from photo_reconstruction.image_loader import ImageLoader
from photo_reconstruction.exif_reader import ExifReader
from photo_reconstruction.image_quality import ImageQualityAssessor
from photo_reconstruction.session_manager import SessionManager
from photo_reconstruction.pipeline import PhoneReconstructionPipeline
from photo_reconstruction.backend_selector import resolve_reconstruction_backend
from photo_reconstruction.photo_set_auditor import PhotoSetQualityAuditor
from photo_reconstruction.video_frame_extractor import VideoFrameExtractor


def reconstruction_display_mode(mesh_path: str | Path) -> str:
    """Return the viewport mode required for a reconstruction output artifact."""
    output_path = Path(mesh_path)
    if output_path.name == "scene_geometry_preview.ply":
        return "cloud"
    if output_path.suffix.lower() == ".obj":
        return "textured"
    return "mesh"


class VideoExtractionWorker(QtCore.QThread):
    """Extract a small, quality-screened image set without blocking the GUI."""

    progress = QtCore.Signal(int, str)
    completed = QtCore.Signal(dict)
    failed = QtCore.Signal(str)

    def __init__(
        self,
        video_paths: List[Path],
        cache_root: Path,
        max_total_frames: int = 40,
        parent: Optional[QtCore.QObject] = None,
    ):
        super().__init__(parent)
        self.video_paths = list(video_paths)
        self.cache_root = Path(cache_root)
        self.max_total_frames = max(1, min(int(max_total_frames), 60))

    def run(self):
        import traceback

        try:
            import_root = self.cache_root / uuid.uuid4().hex
            import_root.mkdir(parents=True, exist_ok=False)
            imports: list[dict[str, Any]] = []
            errors: list[str] = []
            remaining = self.max_total_frames
            total_videos = len(self.video_paths)

            for index, source in enumerate(self.video_paths, start=1):
                if remaining <= 0:
                    errors.append(
                        f"{source.name}: skipped because the video-frame limit for this import was reached."
                    )
                    continue

                videos_left = total_videos - index + 1
                frame_budget = max(1, min(40, remaining // videos_left))
                output_dir = import_root / f"video_{index:02d}"

                self.progress.emit(
                    int(5 + 85 * (index - 1) / max(1, total_videos)),
                    f"Sampling video {index}/{total_videos}: {source.name}",
                )
                try:
                    result = VideoFrameExtractor.extract(
                        source,
                        output_dir,
                        max_frames=frame_budget,
                    )
                    # Make extracted frame basenames globally unique, even when
                    # several videos (or repeated imports) contain the same timestamps.
                    for frame in result.get("frames", []):
                        old_frame_path = Path(frame["path"])
                        new_frame_path = old_frame_path.with_name(
                            f"v{index:02d}_{import_root.name[:8]}_{old_frame_path.name}"
                        )
                        old_frame_path.rename(new_frame_path)
                        frame["path"] = str(new_frame_path)
                        frame["filename"] = new_frame_path.name

                    result["source_path"] = str(source.expanduser().resolve())
                    result["original_filename"] = source.name
                    result["cache_dir"] = str(import_root)
                    (output_dir / "video_extract_manifest.json").write_text(
                        json.dumps(result, indent=2),
                        encoding="utf-8",
                    )
                    imports.append(result)
                    remaining -= int(result.get("saved_frame_count", 0))
                except Exception as exc:
                    errors.append(f"{source.name}: {exc}")

            if not imports:
                shutil.rmtree(import_root, ignore_errors=True)
                details = "\n".join(errors) or "No video could be processed."
                raise RuntimeError(details)

            self.progress.emit(100, "Video frame extraction complete.")
            self.completed.emit({
                "video_imports": imports,
                "errors": errors,
                "cache_dir": str(import_root),
            })
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class ReconstructionWorker(QtCore.QThread):
    """
    Dedicated background worker thread for smartphone 3D photogrammetry.
    Communicates lifecycle, progress, and errors cleanly via Qt signals.
    """

    progress = QtCore.Signal(int, str)
    finished_success = QtCore.Signal(dict)
    failed = QtCore.Signal(str, str)  # (short_error_message, detailed_traceback)

    def __init__(
        self,
        pipeline: PhoneReconstructionPipeline,
        image_paths: List[Path],
        quality_preset: str,
        reference_distance_m: Optional[float],
        backend: str = "native",
        parent: Optional[QtCore.QObject] = None,
        photo_set_report: Optional[Dict[str, Any]] = None,
        video_imports: Optional[List[Dict[str, Any]]] = None,
    ):
        super().__init__(parent)
        self.pipeline = pipeline
        self.image_paths = list(image_paths)
        self.quality_preset = quality_preset
        self.reference_distance_m = reference_distance_m
        self.backend = backend
        self.photo_set_report = photo_set_report or {}
        self.video_imports = list(video_imports or [])

    def _archive_video_sources(self, session_dir: Path):
        """Copy original videos into the session and map frames to source timestamps."""
        from shutil import copy2

        videos_dir = Path(session_dir) / "source_uploads" / "videos"
        manifest: list[dict[str, Any]] = []
        frame_provenance: dict[str, dict[str, Any]] = {}
        archive_errors: list[str] = []

        for index, video in enumerate(self.video_imports, start=1):
            source_path = Path(video.get("source_path", "")).expanduser()
            original_name = Path(
                str(video.get("original_filename") or source_path.name)
            ).name
            archive_relative = None
            archive_error = None

            if source_path.is_file():
                try:
                    videos_dir.mkdir(parents=True, exist_ok=True)
                    archive_name = f"{index:03d}_{original_name}"
                    archive_path = videos_dir / archive_name
                    duplicate_index = 1
                    while archive_path.exists():
                        archive_path = videos_dir / (
                            f"{index:03d}_{source_path.stem}_{duplicate_index}"
                            f"{source_path.suffix}"
                        )
                        duplicate_index += 1
                    copy2(source_path, archive_path)
                    archive_relative = archive_path.relative_to(Path(session_dir)).as_posix()
                except Exception as exc:
                    archive_error = str(exc)
                    archive_errors.append(f"{original_name}: {archive_error}")
            else:
                archive_error = f"Original video is no longer available: {source_path}"
                archive_errors.append(f"{original_name}: {archive_error}")

            video_record = {
                "original_filename": original_name,
                "source_video_archive": archive_relative,
                "archived": bool(archive_relative),
                "archive_error": archive_error,
                "duration_seconds": video.get("duration_seconds"),
                "fps": video.get("fps"),
                "source_frame_count": video.get("source_frame_count"),
                "candidate_frame_count": video.get("candidate_frame_count"),
                "saved_frame_count": video.get("saved_frame_count"),
                "skipped_blurry_count": video.get("skipped_blurry_count", 0),
                "skipped_near_duplicate_count": video.get("skipped_near_duplicate_count", 0),
                "skipped_unreadable_count": video.get("skipped_unreadable_count", 0),
                "sampling_interval_seconds": video.get("sampling_interval_seconds"),
            }
            manifest.append(video_record)

            for frame in video.get("frames", []):
                frame_path_value = frame.get("path")
                if not frame_path_value:
                    continue
                frame_path = Path(frame_path_value).expanduser()
                frame_provenance[str(frame_path.resolve())] = {
                    "source_kind": "video_frame",
                    "source_video": original_name,
                    "source_video_archive": archive_relative,
                    "timestamp_ms": frame.get("timestamp_ms"),
                }

        return manifest, frame_provenance, archive_errors

    def run(self):
        try:
            def progress_callback(pct: int, msg: str):
                self.progress.emit(pct, msg)

            if self.backend == "openmvs":
                from photo_reconstruction.openmvs_backend import OpenMVSBackend
                import os

                session_dir = self.pipeline.session_manager.create_session()
                video_manifest, frame_provenance, video_archive_errors = (
                    self._archive_video_sources(session_dir)
                )
                copied = []
                source_dir = session_dir / "source_uploads"
                working_dir = session_dir / "original_images"
                from photo_reconstruction.image_preparation import (
                    session_relative_path,
                    stage_reconstruction_image,
                )

                input_manifest = []
                staging_errors = []
                for index, source in enumerate(self.image_paths):
                    try:
                        rgb, _ = ImageLoader.load_image(source)
                        staged = stage_reconstruction_image(
                            source,
                            rgb,
                            source_dir,
                            working_dir,
                            index=index,
                        )
                        # Do not keep the previous full-resolution RGB buffer
                        # alive while decoding the next uploaded photograph.
                        del rgb
                        copied.append(Path(staged["sfm_image_path"]))
                        manifest_item = {
                            "original_filename": source.name,
                            "source_archive": str(
                                session_relative_path(
                                    staged["source_archive_path"], session_dir
                                )
                            ),
                            "sfm_filename": staged["sfm_filename"],
                            "working_format": staged["working_format"],
                            "converted_for_sfm": staged["converted_for_sfm"],
                            "source_kind": "photo",
                        }
                        provenance = frame_provenance.get(str(Path(source).resolve()))
                        if provenance:
                            manifest_item.update(provenance)
                        input_manifest.append(manifest_item)
                    except Exception as exc:
                        staging_errors.append({
                            "image": source.name,
                            "reason": str(exc),
                        })

                (session_dir / "input_manifest.json").write_text(
                    json.dumps({
                        "uploaded_count": len(self.image_paths),
                        "uploaded_video_count": len(video_manifest),
                        "sfm_ready_count": len(copied),
                        "source_archive_directory": source_dir.name,
                        "sfm_working_directory": working_dir.name,
                        "video_sources": video_manifest,
                        "video_archive_errors": video_archive_errors,
                        "images": input_manifest,
                        "staging_errors": staging_errors,
                    }, indent=2),
                    encoding="utf-8",
                )

                openmvs_dir = os.environ.get("CLEAR360_OPENMVS_DIR")
                colmap_bin = os.environ.get("CLEAR360_COLMAP_BIN")
                backend_runner = OpenMVSBackend(
                    openmvs_dir=Path(openmvs_dir) if openmvs_dir else None,
                    colmap_bin=colmap_bin,
                )
                result = backend_runner.run(
                    copied,
                    session_dir=session_dir,
                    quality_preset=self.quality_preset,
                    progress_cb=progress_callback,
                    photo_set_report=self.photo_set_report,
                )
                from datetime import datetime
                from photo_reconstruction.quality_report import classify_reconstruction_grade

                registration = dict(result.get("registration", {}))
                mesh_quality = result.get("mesh_quality", {})
                actual_photo_set_report = dict(
                    result.get("photo_set", self.photo_set_report)
                )
                from photo_reconstruction.reconstruction_qa import (
                    remap_camera_overlap_names,
                )

                working_to_original = {
                    item["sfm_filename"]: item["original_filename"]
                    for item in input_manifest
                }
                failed_source_names = list(dict.fromkeys(
                    [
                        working_to_original.get(name, name)
                        for name in result.get("failed_images", [])
                    ]
                    + [item["image"] for item in staging_errors]
                ))
                camera_overlap = registration.get("camera_overlap", {})
                if camera_overlap:
                    camera_overlap = remap_camera_overlap_names(
                        camera_overlap, working_to_original
                    )
                    registration["camera_overlap"] = camera_overlap
                registration["uploaded_count"] = len(self.image_paths)
                registration["failed_images"] = failed_source_names
                registration["registration_completeness_percentage"] = round(
                    100.0 * result.get("registered_count", 0)
                    / max(1, len(self.image_paths)),
                    1,
                )
                if staging_errors:
                    actual_photo_set_report["staging_errors"] = staging_errors
                    actual_photo_set_report.setdefault("warnings", []).append(
                        f"{len(staging_errors)} uploaded image(s) could not be staged for OpenMVS."
                    )
                    actual_photo_set_report["status"] = "review"
                geometry_quality = mesh_quality.get("geometry") or {}
                mesh_warnings = mesh_quality.get("warnings", [])
                registration_warnings = list(registration.get("warnings", []))
                registration_warnings.extend(camera_overlap.get("warnings", []))
                registered_count = result.get("registered_count", 0)
                reprojection_error = result.get("reprojection_error_px")
                reconstruction_grade = classify_reconstruction_grade(
                    uploaded_count=len(self.image_paths),
                    registered_count=registered_count,
                    reprojection_error_px=reprojection_error,
                    mesh_quality=mesh_quality,
                    camera_overlap=registration.get("camera_overlap", {}),
                    photo_set=actual_photo_set_report,
                )
                preview_only = bool(result.get("preview_only", False))
                if preview_only:
                    reconstruction_grade = "PREVIEW_ONLY"
                backend_label = result.get("backend_label", "COLMAP + OpenMVS")
                report = {
                    "session_id": session_dir.name,
                    "reconstruction_grade": reconstruction_grade,
                    "preview_only": preview_only,
                    "output_mode": "geometry_only" if preview_only else "textured_mesh",
                    "completeness_percentage": round(
                        100.0 * registered_count / max(1, len(self.image_paths)), 1
                    ),
                    "backend": backend_label,
                    "uploaded_count": len(self.image_paths),
                    "registered_count": result.get("registered_count", 0),
                    "failed_images": failed_source_names,
                    "image_counts": {
                        "uploaded": len(self.image_paths),
                        "registered": registered_count,
                        "failed": len(failed_source_names),
                    },
                    "registration": registration,
                    "camera_overlap": camera_overlap,
                    "camera_calibration": registration.get("camera_calibration", {}),
                    "pipeline_configuration": result.get("pipeline_configuration", {}),
                    "visibility_filter": result.get("visibility_filter", {}),
                    "dense_ply_unfiltered": str(result.get("dense_ply_unfiltered", "")),
                    "input_manifest": input_manifest,
                    "video_sources": video_manifest,
                    "video_archive_errors": video_archive_errors,
                    "staging_errors": staging_errors,
                    "photo_set": actual_photo_set_report,
                    "geometric_metrics": {
                        "sparse_points": result.get("sparse_point_count", 0),
                        "dense_points": result.get("dense_point_count"),
                        "dense_points_before_visibility_filter": result.get("dense_point_count_unfiltered"),
                        "mesh_vertices": geometry_quality.get("vertex_count", 0),
                        "mesh_triangles": geometry_quality.get("face_count", 0),
                        "mean_reprojection_error_px": result.get("reprojection_error_px"),
                    },
                    "mesh_quality": mesh_quality,
                    "diagnostics": {
                        "has_failures": bool(failed_source_names),
                        "failure_reasons": [
                            f"Image '{name}' was not registered by COLMAP or could not be staged."
                            for name in failed_source_names
                        ],
                        "registration_warnings": registration_warnings,
                        "mesh_warnings": mesh_warnings,
                        "guidance": (
                            "Some uploaded photographs were not registered. "
                            "Review failed_images and the reconstruction diagnostics."
                            if failed_source_names else
                            "Review camera overlap and mesh quality warnings before using this model."
                            if registration_warnings or mesh_warnings else
                            "No camera-overlap or mesh QA warnings were reported."
                        ),
                    },
                    "notes": (
                        "Fast geometry-only preview; refinement and texturing were skipped."
                        if preview_only else "COLMAP + OpenMVS reconstruction completed."
                    ),
                    "mesh_ply": str(result["mesh_ply"]),
                    "mesh_obj": str(result.get("mesh_obj") or ""),
                    "mesh_glb": str(result.get("mesh_glb") or ""),
                    "dense_ply": str(result["dense_ply"]),
                    "log_file": str(result["log_file"]),
                    "mesh_quality_report": str(result.get("mesh_quality_report", "")),
                    "orientation": result.get("orientation"),
                    "created_at": datetime.now().astimezone().isoformat(),
                }
                (session_dir / "report.json").write_text(
                    json.dumps(report, indent=2), encoding="utf-8"
                )
                res = {
                    "success": True,
                    "session_id": session_dir.name,
                    "session_dir": session_dir,
                    "mesh_ply": result["mesh_ply"],
                    "mesh_viewer": result.get("mesh_obj", result["mesh_ply"]),
                    "mesh_glb": result.get("mesh_glb"),
                    "preview_only": preview_only,
                    "dense_ply": result["dense_ply"],
                    "report": report,
                    "photo_set_report": actual_photo_set_report,
                    "video_sources": video_manifest,
                }
            else:
                res = self.pipeline.run_pipeline(
                    image_paths=self.image_paths,
                    quality_preset=self.quality_preset,
                    reference_distance_m=self.reference_distance_m,
                    progress_cb=progress_callback,
                    photo_set_report=self.photo_set_report,
                )
                if res.get("session_dir") and self.video_imports:
                    session_dir = Path(res["session_dir"])
                    video_manifest, frame_provenance, video_archive_errors = (
                        self._archive_video_sources(session_dir)
                    )
                    input_manifest_path = session_dir / "input_manifest.json"
                    if input_manifest_path.is_file():
                        try:
                            input_manifest_data = json.loads(
                                input_manifest_path.read_text(encoding="utf-8")
                            )
                        except (OSError, json.JSONDecodeError):
                            input_manifest_data = {}
                        for image_record in input_manifest_data.get("images", []):
                            source_name = image_record.get("original_filename")
                            matching = next(
                                (
                                    provenance
                                    for frame_path, provenance in frame_provenance.items()
                                    if Path(frame_path).name == source_name
                                ),
                                None,
                            )
                            if matching:
                                image_record.update(matching)
                        input_manifest_data["uploaded_video_count"] = len(video_manifest)
                        input_manifest_data["video_sources"] = video_manifest
                        input_manifest_data["video_archive_errors"] = video_archive_errors
                        input_manifest_path.write_text(
                            json.dumps(input_manifest_data, indent=2),
                            encoding="utf-8",
                        )
                    report = dict(res.get("report") or {})
                    report["video_sources"] = video_manifest
                    report["video_archive_errors"] = video_archive_errors
                    (session_dir / "report.json").write_text(
                        json.dumps(report, indent=2),
                        encoding="utf-8",
                    )
                    res["report"] = report
                    res["video_sources"] = video_manifest

            if res.get("success", False):
                if self.photo_set_report:
                    report = dict(res.get("report") or {})
                    actual_photo_set_report = (
                        res.get("photo_set_report")
                        or report.get("photo_set")
                        or self.photo_set_report
                    )
                    report["photo_set"] = actual_photo_set_report
                    diagnostics = dict(report.get("diagnostics") or {})
                    diagnostics["photo_set_warnings"] = actual_photo_set_report.get("warnings", [])
                    report["diagnostics"] = diagnostics
                    res["report"] = report
                    res["photo_set_report"] = actual_photo_set_report

                    session_dir = res.get("session_dir")
                    if session_dir:
                        session_dir = Path(session_dir)
                        (session_dir / "photo_set_report.json").write_text(
                            json.dumps(actual_photo_set_report, indent=2),
                            encoding="utf-8",
                        )
                        (session_dir / "report.json").write_text(
                            json.dumps(report, indent=2),
                            encoding="utf-8",
                        )
                self.finished_success.emit(res)
            else:
                report = res.get("report", {})
                notes = report.get("notes") or "Camera registration failed for the uploaded photographs."
                self.failed.emit(notes, "")
        except Exception as exc:
            import traceback

            tb = traceback.format_exc()
            self.failed.emit(str(exc), tb)


class PhoneReconstructionPanel(QtWidgets.QWidget):
    """
    Dedicated GUI sidebar panel for Smartphone Photo to 3D World Reconstruction.
    """

    reconstruction_completed = QtCore.Signal(str, str)  # (session_id, mesh_ply_path)
    load_session_requested = QtCore.Signal(str)          # session_id
    display_mode_changed = QtCore.Signal(str)            # 'mesh' or 'cloud'

    def __init__(self, data_root: Optional[Path] = None, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self.setFixedWidth(320)
        self.data_root = data_root
        self.session_manager = SessionManager(data_root)
        self.pipeline = PhoneReconstructionPipeline(data_root)
        self.worker: Optional[ReconstructionWorker] = None
        self.video_extraction_worker: Optional[VideoExtractionWorker] = None

        self.selected_image_paths: List[Path] = []
        self.image_metadata: Dict[str, Dict[str, Any]] = {}
        self.video_imports: List[Dict[str, Any]] = []
        self.video_cache_root = self.session_manager.root_dir / "video_frame_cache"
        self.current_session_id: Optional[str] = None

        self._init_ui()
        self._refresh_session_list()

    def _init_ui(self):
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Header Title
        title_box = QtWidgets.QWidget()
        title_layout = QtWidgets.QVBoxLayout(title_box)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(2)

        lbl_title = QtWidgets.QLabel("PHOTO → 3D WORLD")
        lbl_title.setStyleSheet("font-size: 16px; font-weight: bold; color: #a855f7; letter-spacing: 1px;")
        lbl_subtitle = QtWidgets.QLabel("Smartphone Photogrammetry & SfM")
        lbl_subtitle.setStyleSheet("font-size: 11px; color: #94a3b8;")
        title_layout.addWidget(lbl_title)
        title_layout.addWidget(lbl_subtitle)
        main_layout.addWidget(title_box)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll_content = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(scroll_content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # ---------------------------------------------------------------------
        # 1. Photograph Upload & File List
        # ---------------------------------------------------------------------
        grp_upload = QtWidgets.QGroupBox("1. Smartphone Photographs")
        grp_up_layout = QtWidgets.QVBoxLayout(grp_upload)
        grp_up_layout.setSpacing(6)

        btn_row = QtWidgets.QHBoxLayout()
        self.btn_add_photos = QtWidgets.QPushButton("📁 Add Photos...")
        self.btn_add_photos.setStyleSheet("background-color: #7e22ce; color: #ffffff; font-weight: bold;")
        self.btn_add_photos.clicked.connect(self._on_add_photos_clicked)

        self.btn_clear_photos = QtWidgets.QPushButton("🗑️ Clear")
        self.btn_clear_photos.clicked.connect(self._on_clear_photos_clicked)

        btn_row.addWidget(self.btn_add_photos)
        btn_row.addWidget(self.btn_clear_photos)
        grp_up_layout.addLayout(btn_row)

        self.btn_add_video = QtWidgets.QPushButton("🎥 Add Walkaround Video...")
        self.btn_add_video.setStyleSheet(
            "background-color: #0e7490; color: #ffffff; font-weight: bold;"
        )
        self.btn_add_video.clicked.connect(self._on_add_video_clicked)
        grp_up_layout.addWidget(self.btn_add_video)

        self.lbl_video_hint = QtWidgets.QLabel(
            "MP4 / MOV / AVI / MKV · extracts up to 40 sharp, spaced frames. "
            "Walk around the subject; panning in place is not enough."
        )
        self.lbl_video_hint.setWordWrap(True)
        self.lbl_video_hint.setStyleSheet("font-size: 10px; color: #94a3b8;")
        grp_up_layout.addWidget(self.lbl_video_hint)

        self.list_photos = QtWidgets.QListWidget()
        self.list_photos.setFixedHeight(120)
        self.list_photos.setStyleSheet("background-color: #161821; border: 1px solid #282c3c; border-radius: 4px;")
        self.list_photos.currentRowChanged.connect(self._on_photo_selected)
        grp_up_layout.addWidget(self.list_photos)

        self.lbl_photo_count = QtWidgets.QLabel("0 photographs selected (min 2 native / 6 OpenMVS; 20–40+ recommended)")
        self.lbl_photo_count.setStyleSheet("font-size: 10px; color: #94a3b8;")
        grp_up_layout.addWidget(self.lbl_photo_count)

        self.lbl_photo_set_summary = QtWidgets.QLabel(
            "Photo-set check: add photographs to inspect duplicates, image quality and camera consistency."
        )
        self.lbl_photo_set_summary.setWordWrap(True)
        self.lbl_photo_set_summary.setStyleSheet(
            "font-size: 10px; color: #94a3b8; padding: 4px; "
            "background-color: #161821; border-radius: 4px;"
        )
        grp_up_layout.addWidget(self.lbl_photo_set_summary)

        self.btn_capture_guide = QtWidgets.QPushButton("📖 Capture Guidelines")
        self.btn_capture_guide.setStyleSheet("background-color: #1e2230; font-size: 11px;")
        self.btn_capture_guide.clicked.connect(self._on_show_capture_guide)
        grp_up_layout.addWidget(self.btn_capture_guide)

        layout.addWidget(grp_upload)

        # ---------------------------------------------------------------------
        # 2. Selected Photo EXIF & Quality Inspector
        # ---------------------------------------------------------------------
        grp_meta = QtWidgets.QGroupBox("2. Photo Diagnostics & EXIF")
        grp_meta_layout = QtWidgets.QVBoxLayout(grp_meta)
        grp_meta_layout.setSpacing(4)

        self.lbl_meta_dims = QtWidgets.QLabel("Dimensions: --")
        self.lbl_meta_camera = QtWidgets.QLabel("Camera: --")
        self.lbl_meta_focal = QtWidgets.QLabel("Focal Length: --")
        self.lbl_meta_quality = QtWidgets.QLabel("Quality Rating: --")
        self.lbl_meta_quality.setStyleSheet("font-weight: bold; color: #38bdf8;")

        for lbl in [self.lbl_meta_dims, self.lbl_meta_camera, self.lbl_meta_focal, self.lbl_meta_quality]:
            lbl.setStyleSheet(lbl.styleSheet() + " font-size: 11px;")
            grp_meta_layout.addWidget(lbl)

        layout.addWidget(grp_meta)

        # ---------------------------------------------------------------------
        # 3. Automatic Reconstruction
        # ---------------------------------------------------------------------
        grp_settings = QtWidgets.QGroupBox("3. Automatic 3D Reconstruction")
        grp_set_layout = QtWidgets.QVBoxLayout(grp_settings)
        grp_set_layout.setSpacing(6)

        self.lbl_auto_engine = QtWidgets.QLabel(
            "CLEAR360 detects the available 3D engine automatically. "
            "Choose the reconstruction quality below before starting."
        )
        self.lbl_auto_engine.setWordWrap(True)
        self.lbl_auto_engine.setStyleSheet("font-size: 11px; color: #cbd5e1;")
        grp_set_layout.addWidget(self.lbl_auto_engine)

        self.lbl_auto_quality = QtWidgets.QLabel()
        self.lbl_auto_quality.setStyleSheet("font-size: 10px; color: #38bdf8;")
        grp_set_layout.addWidget(self.lbl_auto_quality)

        self.combo_quality_preset = QtWidgets.QComboBox()
        self.combo_quality_preset.addItem(
            "Fast Preview — geometry only, target under 15 min", "fast"
        )
        self.combo_quality_preset.addItem(
            "Standard — full refinement and textured exports", "standard"
        )
        self.combo_quality_preset.addItem(
            "High — more detail, more processing time and memory", "high"
        )
        self.combo_quality_preset.currentIndexChanged.connect(
            self._on_quality_preset_changed
        )
        grp_set_layout.addWidget(self.combo_quality_preset)
        self._on_quality_preset_changed(self.combo_quality_preset.currentIndex())

        layout.addWidget(grp_settings)

        # ---------------------------------------------------------------------
        # 4. Reconstruction Execution & Progress
        # ---------------------------------------------------------------------
        grp_exec = QtWidgets.QGroupBox("4. Reconstruction Engine")
        grp_exec_layout = QtWidgets.QVBoxLayout(grp_exec)
        grp_exec_layout.setSpacing(6)

        self.btn_start = QtWidgets.QPushButton("🚀 Start 3D Reconstruction")
        self.btn_start.setStyleSheet(
            "background-color: #059669; color: #ffffff; font-weight: bold; padding: 8px; font-size: 13px;"
        )
        self.btn_start.clicked.connect(self._on_start_clicked)
        grp_exec_layout.addWidget(self.btn_start)

        self.prog_bar = QtWidgets.QProgressBar()
        self.prog_bar.setRange(0, 100)
        self.prog_bar.setValue(0)
        self.prog_bar.setTextVisible(True)
        grp_exec_layout.addWidget(self.prog_bar)

        self.lbl_status = QtWidgets.QLabel("Ready for photograph upload.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("font-size: 10px; color: #38bdf8;")
        grp_exec_layout.addWidget(self.lbl_status)

        self.lbl_elapsed = QtWidgets.QLabel("")
        self.lbl_elapsed.setStyleSheet("font-size: 10px; color: #a5f3fc; font-weight: bold;")
        grp_exec_layout.addWidget(self.lbl_elapsed)

        layout.addWidget(grp_exec)

        # ---------------------------------------------------------------------
        # 5. Session History & Result Viewer
        # ---------------------------------------------------------------------
        grp_sessions = QtWidgets.QGroupBox("5. Saved Sessions")
        grp_sess_layout = QtWidgets.QVBoxLayout(grp_sessions)
        grp_sess_layout.setSpacing(6)

        self.combo_sessions = QtWidgets.QComboBox()
        self.combo_sessions.currentIndexChanged.connect(self._on_session_changed)
        grp_sess_layout.addWidget(self.combo_sessions)

        btn_sess_row = QtWidgets.QHBoxLayout()
        self.btn_open_scene = QtWidgets.QPushButton("👁️ Open in 3D View")
        self.btn_open_scene.setStyleSheet("background-color: #0284c7; font-weight: bold;")
        self.btn_open_scene.clicked.connect(self._on_open_scene_clicked)

        self.btn_view_report = QtWidgets.QPushButton("📋 Report")
        self.btn_view_report.clicked.connect(self._on_view_report_clicked)

        btn_sess_row.addWidget(self.btn_open_scene)
        btn_sess_row.addWidget(self.btn_view_report)
        grp_sess_layout.addLayout(btn_sess_row)

        # 3D View Display Mode: Surface Mesh vs Point Cloud
        lbl_display = QtWidgets.QLabel("3D View Display Mode:")
        lbl_display.setStyleSheet("font-size: 11px; color: #94a3b8; font-weight: bold; margin-top: 4px;")
        grp_sess_layout.addWidget(lbl_display)

        display_row = QtWidgets.QHBoxLayout()
        self.btn_view_tex = QtWidgets.QPushButton("🎨 Textured")
        self.btn_view_tex.setCheckable(True)
        self.btn_view_tex.setChecked(True)
        self.btn_view_tex.setStyleSheet(
            "background-color: #10b981; color: #ffffff; font-weight: bold; padding: 6px; border-radius: 4px;"
        )
        self.btn_view_tex.clicked.connect(lambda: self._on_display_mode_clicked("textured"))

        self.btn_view_mesh = QtWidgets.QPushButton("🧊 Surface")
        self.btn_view_mesh.setCheckable(True)
        self.btn_view_mesh.setChecked(False)
        self.btn_view_mesh.setStyleSheet(
            "background-color: #334155; color: #cbd5e1; font-weight: bold; padding: 6px; border-radius: 4px;"
        )
        self.btn_view_mesh.clicked.connect(lambda: self._on_display_mode_clicked("mesh"))

        self.btn_view_cloud = QtWidgets.QPushButton("🔍 Cloud")
        self.btn_view_cloud.setCheckable(True)
        self.btn_view_cloud.setChecked(False)
        self.btn_view_cloud.setStyleSheet(
            "background-color: #334155; color: #cbd5e1; font-weight: bold; padding: 6px; border-radius: 4px;"
        )
        self.btn_view_cloud.clicked.connect(lambda: self._on_display_mode_clicked("cloud"))

        display_row.addWidget(self.btn_view_tex)
        display_row.addWidget(self.btn_view_mesh)
        display_row.addWidget(self.btn_view_cloud)
        grp_sess_layout.addLayout(display_row)

        layout.addWidget(grp_sessions)
        layout.addStretch()

        scroll.setWidget(scroll_content)
        main_layout.addWidget(scroll)

    # -------------------------------------------------------------------------
    # Event Handlers & User Actions
    # -------------------------------------------------------------------------
    def _on_add_photos_clicked(self):
        """Open file dialog to pick smartphone images."""
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Smartphone Photographs",
            "",
            "Images (*.jpg *.jpeg *.png *.heic *.heif *.tif *.tiff *.bmp);;All Files (*)",
        )
        if not files:
            return

        for f in files:
            p = Path(f)
            if p not in self.selected_image_paths:
                self.selected_image_paths.append(p)
                self.list_photos.addItem(p.name)

                # Pre-analyze metadata
                try:
                    rgb, meta = ImageLoader.load_image(p)
                    c_info = ExifReader.get_camera_info(p, meta["width"], meta["height"])
                    q_res = ImageQualityAssessor.evaluate(rgb)
                    self.image_metadata[str(p.resolve())] = {
                        "path": str(p.resolve()),
                        "meta": meta,
                        "exif": c_info,
                        "quality": q_res,
                    }
                except Exception as e:
                    self.image_metadata[str(p.resolve())] = {
                        "path": str(p.resolve()),
                        "error": str(e),
                    }

        count = len(self.selected_image_paths)
        video_frame_count = sum(
            int(item.get("saved_frame_count", 0) or 0)
            for item in self.video_imports
        )
        self.lbl_photo_count.setText(
            f"{count} views selected · {video_frame_count} extracted from video · "
            "20–40+ well-spaced views recommended"
        )
        if count > 0 and self.list_photos.currentRow() == -1:
            self.list_photos.setCurrentRow(0)
        self._refresh_photo_set_summary()
        if count >= 2:
            self.lbl_status.setText(
                f"{count} photographs ready. CLEAR360 will select the reconstruction engine automatically."
            )

    def _on_add_video_clicked(self):
        """Import one or more walkaround clips and extract useful still frames."""
        if self.video_extraction_worker and self.video_extraction_worker.isRunning():
            return

        files, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Walkaround Videos",
            "",
            "Videos (*.mp4 *.mov *.m4v *.avi *.mkv *.webm *.3gp);;All Files (*)",
        )
        if not files:
            return
        if len(files) > 6:
            QtWidgets.QMessageBox.warning(
                self,
                "Too many videos",
                "Select at most six clips per import. For one object, one continuous walkaround clip is usually best.",
            )
            return

        existing_video_frames = sum(
            int(item.get("saved_frame_count", 0) or 0)
            for item in self.video_imports
        )
        remaining_budget = 60 - existing_video_frames
        if remaining_budget < 6:
            QtWidgets.QMessageBox.warning(
                self,
                "Video frame limit reached",
                "This upload already contains 60 extracted video frames. Clear the current selection before importing another clip.",
            )
            return

        self.btn_add_photos.setEnabled(False)
        self.btn_add_video.setEnabled(False)
        self.btn_clear_photos.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.prog_bar.setValue(0)
        self.lbl_status.setText("Preparing video frame extraction...")
        self.lbl_status.setStyleSheet("font-size: 10px; color: #38bdf8;")

        self.video_extraction_worker = VideoExtractionWorker(
            video_paths=[Path(path) for path in files],
            cache_root=self.video_cache_root,
            max_total_frames=min(40, remaining_budget),
            parent=self,
        )
        self.video_extraction_worker.progress.connect(self._on_video_extraction_progress)
        self.video_extraction_worker.completed.connect(self._on_video_extraction_completed)
        self.video_extraction_worker.failed.connect(self._on_video_extraction_failed)
        self.video_extraction_worker.finished.connect(
            self._on_video_extraction_thread_finished
        )
        self.video_extraction_worker.start()

    @QtCore.Slot(int, str)
    def _on_video_extraction_progress(self, percent: int, message: str):
        self.prog_bar.setValue(percent)
        self.lbl_status.setText(message)

    @QtCore.Slot(dict)
    def _on_video_extraction_completed(self, result: dict):
        self.btn_add_photos.setEnabled(True)
        self.btn_add_video.setEnabled(True)
        self.btn_clear_photos.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.prog_bar.setValue(100)

        imported_videos = result.get("video_imports", [])
        added_frames = 0
        for video in imported_videos:
            self.video_imports.append(video)
            for frame in video.get("frames", []):
                path = Path(frame.get("path", "")).expanduser()
                if not path.is_file() or path in self.selected_image_paths:
                    continue
                self.selected_image_paths.append(path)
                timestamp_ms = int(frame.get("timestamp_ms", 0) or 0)
                self.list_photos.addItem(
                    f"{path.name} · {video.get('original_filename', 'video')} "
                    f"@ {timestamp_ms / 1000.0:.2f}s"
                )
                try:
                    rgb, meta = ImageLoader.load_image(path)
                    exif = ExifReader.get_camera_info(path, meta["width"], meta["height"])
                    quality = frame.get("quality") or ImageQualityAssessor.evaluate(rgb)
                    self.image_metadata[str(path.resolve())] = {
                        "path": str(path.resolve()),
                        "meta": meta,
                        "exif": exif,
                        "quality": quality,
                        "source_kind": "video_frame",
                        "source_video": video.get("original_filename"),
                        "timestamp_ms": timestamp_ms,
                    }
                    del rgb
                except Exception as exc:
                    self.image_metadata[str(path.resolve())] = {
                        "path": str(path.resolve()),
                        "error": str(exc),
                        "source_kind": "video_frame",
                        "source_video": video.get("original_filename"),
                        "timestamp_ms": timestamp_ms,
                    }
                added_frames += 1

        count = len(self.selected_image_paths)
        self.lbl_photo_count.setText(
            f"{count} views selected · {added_frames} new video frames from "
            f"{len(imported_videos)} clip(s) · max 60 video frames per selection"
        )
        if count and self.list_photos.currentRow() == -1:
            self.list_photos.setCurrentRow(0)
        self._refresh_photo_set_summary()

        if added_frames:
            self.lbl_status.setText(
                f"Extracted {added_frames} usable frame(s). Review the photo-set check before reconstruction."
            )
        else:
            self.lbl_status.setText("No new usable frames were added.")

        errors = result.get("errors", [])
        if errors:
            QtWidgets.QMessageBox.warning(
                self,
                "Some videos could not be processed",
                "\n".join(errors),
            )

        if imported_videos:
            warnings = [
                warning
                for item in imported_videos
                for warning in item.get("warnings", [])
            ]
            if warnings:
                QtWidgets.QMessageBox.information(
                    self,
                    "Video frames extracted",
                    "\n".join(dict.fromkeys(warnings)),
                )


    @QtCore.Slot(str)
    def _on_video_extraction_failed(self, error: str):
        self.btn_add_photos.setEnabled(True)
        self.btn_add_video.setEnabled(True)
        self.btn_clear_photos.setEnabled(True)
        self.btn_start.setEnabled(True)
        self.prog_bar.setValue(0)
        self.lbl_status.setText("Video import failed. Existing selected photographs were preserved.")
        self.lbl_status.setStyleSheet("font-size: 10px; color: #ef4444;")
        QtWidgets.QMessageBox.warning(
            self,
            "Video import failed",
            error,
        )

    @QtCore.Slot()
    def _on_video_extraction_thread_finished(self):
        """Release the worker reference only after its QThread has stopped."""
        self.video_extraction_worker = None

    def _cleanup_video_import_cache(self):
        """Remove only generated frame-cache folders owned by this panel."""
        allowed_root = self.video_cache_root.expanduser().resolve()
        cache_dirs = {
            Path(item.get("cache_dir", "")).expanduser().resolve()
            for item in self.video_imports
            if item.get("cache_dir")
        }
        for cache_dir in cache_dirs:
            try:
                cache_dir.relative_to(allowed_root)
            except ValueError:
                continue
            if cache_dir != allowed_root and cache_dir.is_dir():
                shutil.rmtree(cache_dir, ignore_errors=True)

    def _refresh_photo_set_summary(self):
        """Show whole-upload diagnostics before users start expensive reconstruction."""
        if not self.selected_image_paths:
            self.lbl_photo_set_summary.setText(
                "Photo-set check: add photographs to inspect duplicates, image quality and camera consistency."
            )
            self.lbl_photo_set_summary.setStyleSheet(
                "font-size: 10px; color: #94a3b8; padding: 4px; "
                "background-color: #161821; border-radius: 4px;"
            )
            return None

        records = []
        for image_path in self.selected_image_paths:
            key = str(image_path.resolve())
            record = dict(self.image_metadata.get(key) or {})
            record.setdefault("path", key)
            records.append(record)
        report = PhotoSetQualityAuditor.audit(records)

        quality = report.get("image_quality", {})
        camera = report.get("camera", {})
        overlap = report.get("overlap", {})
        mean_score = quality.get("mean_score")
        mean_score_text = f"{mean_score:.1f}/100" if mean_score is not None else "not available"
        lines = [
            f"Photo set: {str(report.get('status', 'unknown')).upper()}",
            (
                f"{report.get('valid_photo_count', 0)}/{report.get('photo_count', len(records))} readable"
                f" · {report.get('unique_photo_count', 0)} unique"
                f" · {report.get('duplicate_image_count', 0)} exact duplicates"
            ),
            (
                f"Image quality: avg {mean_score_text}"
                f" · blurry {quality.get('blurry_count', 0)}"
                f" · low-feature {quality.get('low_feature_count', 0)}"
                f" · rejected {quality.get('rejected_count', 0)}"
            ),
            (
                "Camera/lens mix detected"
                if camera.get("mixed_lenses_detected")
                else f"EXIF camera metadata: {camera.get('metadata_coverage_percentage', 0)}% available"
            ),
            (
                "Visual overlap: measured during camera reconstruction"
                if not overlap.get("available")
                else f"Visual overlap: {overlap.get('status', 'measured')}"
            ),
        ]
        if len(self.selected_image_paths) < 20:
            lines.append(
                f"Coverage note: {len(self.selected_image_paths)} views is only the OpenMVS minimum "
                "of 6; use 20–40+ well-overlapped views for detailed object coverage."
            )
        warnings = report.get("warnings", [])
        if warnings:
            lines.append("Review: " + " ".join(warnings[:2]))

        self.lbl_photo_set_summary.setText("\n".join(lines))
        status = report.get("status")
        color = "#22c55e" if status == "ready" else "#eab308" if status == "review" else "#ef4444"
        self.lbl_photo_set_summary.setStyleSheet(
            f"font-size: 10px; color: {color}; padding: 4px; "
            "background-color: #161821; border-radius: 4px;"
        )
        return report

    def _on_clear_photos_clicked(self):
        """Clear selected images and only the generated video-frame cache."""
        if self.video_extraction_worker and self.video_extraction_worker.isRunning():
            return
        self._cleanup_video_import_cache()
        self.video_imports.clear()
        self.selected_image_paths.clear()
        self.image_metadata.clear()
        self.list_photos.clear()
        self.lbl_photo_count.setText(
            "0 views selected (min 2 native / 6 OpenMVS; 20–40+ recommended)"
        )
        self._reset_meta_labels()
        self._refresh_photo_set_summary()

    def _on_show_capture_guide(self):
        """Display smartphone capture guidelines dialog."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("CLEAR360 — Photo-to-3D Capture Guide")
        dlg.resize(620, 560)
        layout = QtWidgets.QVBoxLayout(dlg)

        text = QtWidgets.QTextBrowser()
        text.setHtml("""
        <h3 style='color: #a855f7;'>CLEAR360 — Capture Guide for Any Static Subject</h3>
        <p>CLEAR360 reconstructs objects and environments from overlapping photographs. The goal is to show the same physical surfaces in several images while moving the camera around the subject.</p>

        <h4>1. Capture a connected sequence</h4>
        <ul>
            <li><b>60–80% visual overlap:</b> Each photo should share recognizable details with nearby photos. Avoid large gaps between viewpoints.</li>
            <li><b>Move the camera physically:</b> Walk around the subject in a loop, arc or grid. Panning from one standing position does not create enough viewpoint change.</li>
            <li><b>Cover different heights:</b> Capture low, eye-level and elevated/oblique views where accessible. Include the top and lower surfaces when they matter.</li>
            <li><b>Keep the subject in view:</b> Do not crop important edges or let the subject disappear between consecutive photographs.</li>
        </ul>

        <h4>2. Keep camera settings consistent</h4>
        <ul>
            <li>Use the same physical camera and lens for one sequence whenever possible. Avoid switching between ultra-wide, 1x and telephoto lenses.</li>
            <li>Avoid digital zoom. Keep image dimensions and orientation consistent where practical.</li>
            <li>Use sharp focus, adequate light and a steady hand. Avoid motion blur, strong exposure changes and aggressive filters.</li>
            <li>Upload original-resolution photographs. CLEAR360 keeps original uploads and creates working copies where format conversion is needed.</li>
        </ul>

        <h4>Video walkaround option</h4>
        <ul>
            <li>Use <b>Add Walkaround Video</b> to select a steady MP4 or MOV clip. CLEAR360 samples up to 40 candidate frames and skips severely blurred or near-identical adjacent frames.</li>
            <li>Walk physically around the subject in one connected orbit. Keep the subject visible, move slowly, and avoid sudden turns or zoom changes.</li>
            <li>Video from one fixed position while panning is not enough: the camera must change position to create parallax. The extracted frame count is not proof of overlap; COLMAP checks camera registration later.</li>
            <li>The original video is preserved with the reconstruction session, together with frame timestamps.</li>
        </ul>

        <h4>3. Choose a capture path for the subject</h4>
        <ul>
            <li><b>Single object:</b> Capture a complete orbit with overlapping front, side, rear and elevated views. Include close views for fine details without losing wider context.</li>
            <li><b>Vehicle or large object:</b> Move around the full perimeter and capture multiple elevations. Include wheels, undersides or recesses only where they are visible from safe viewpoints.</li>
            <li><b>Room or building:</b> Capture connected paths through the space and overlapping views of corners, openings, walls and ceiling/floor transitions.</li>
            <li><b>Outdoor environment:</b> Move along a continuous route with overlapping views. Keep enough common landmarks between adjacent positions.</li>
        </ul>

        <h4>4. Avoid difficult surfaces and motion</h4>
        <ul>
            <li>Keep people, vehicles, trees in strong wind, water and other moving objects out of the capture where possible.</li>
            <li>Plain, glossy, reflective, transparent or textureless surfaces are difficult to reconstruct. Add more viewpoints and diffuse lighting; do not expect missing surfaces to be inferred reliably.</li>
            <li>Avoid repetitive patterns without unique landmarks and avoid large blank regions.</li>
        </ul>

        <p><b>Before processing:</b> CLEAR360 checks readability, exact duplicates, blur, exposure, feature density, camera/lens metadata and image dimensions. True visual overlap is assessed during camera matching, not guessed from image sharpness alone.</p>
        """)
        layout.addWidget(text)

        btn_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
        btn_box.accepted.connect(dlg.accept)
        layout.addWidget(btn_box)
        dlg.exec()

    def _on_photo_selected(self, row: int):
        """Display metadata and quality diagnostics for selected photo."""
        if row < 0 or row >= len(self.selected_image_paths):
            self._reset_meta_labels()
            return

        p = self.selected_image_paths[row]
        data = self.image_metadata.get(str(p.resolve()), {})

        if "error" in data:
            self.lbl_meta_dims.setText(f"Error: {data['error']}")
            return

        meta = data.get("meta", {})
        exif = data.get("exif", {})
        q = data.get("quality", {})

        w = meta.get("width", "--")
        h = meta.get("height", "--")
        self.lbl_meta_dims.setText(f"Dimensions: {w} × {h} px")

        make = exif.get("make", "")
        model = exif.get("model", "Smartphone")
        cam_str = f"{make} {model}".strip() or "Standard Smartphone"
        self.lbl_meta_camera.setText(f"Camera: {cam_str}")

        fl = exif.get("focal_length_mm")
        fl_str = f"{fl:.1f} mm" if fl else "Estimated"
        self.lbl_meta_focal.setText(f"Focal Length: {fl_str}")

        q_score = q.get("quality_score", 0.0)
        q_stat = q.get("status", "--")
        color = "#22c55e" if q_score >= 70.0 else ("#eab308" if q_score >= 50.0 else "#ef4444")
        self.lbl_meta_quality.setText(f"Quality Rating: {q_score}/100 ({q_stat})")
        self.lbl_meta_quality.setStyleSheet(f"font-weight: bold; color: {color};")

    def _reset_meta_labels(self):
        self.lbl_meta_dims.setText("Dimensions: --")
        self.lbl_meta_camera.setText("Camera: --")
        self.lbl_meta_focal.setText("Focal Length: --")
        self.lbl_meta_quality.setText("Quality Rating: --")
        self.lbl_meta_quality.setStyleSheet("font-weight: bold; color: #94a3b8;")

    def _on_quality_preset_changed(self, index: int = -1):
        """Explain the resource/detail trade-off for the selected preset."""
        if not hasattr(self, "combo_quality_preset"):
            return
        preset = self.combo_quality_preset.currentData()
        descriptions = {
            "fast": (
                "Fast Preview: 800 px inputs · 1500 SIFT features · low-res geometry only · "
                "skips refinement and texturing. Under-15-minute target is not guaranteed."
            ),
            "standard": (
                "Quality: Standard · 1440 px inputs / 1400 px MVS · 6000 SIFT features · "
                "balanced 4-view / 2-iteration depth matching · full refinement and "
                "2048 px textured OBJ/GLB exports"
            ),
            "high": (
                "Quality: High · 2400 px feature images · 8192 SIFT features · "
                "higher RAM use and longer CPU processing"
            ),
        }
        self.lbl_auto_quality.setText(
            descriptions.get(preset, "Quality: Fast Preview")
        )

    def _on_start_clicked(self):
        """Run the best installed reconstruction engine with automatic settings."""
        if self.video_extraction_worker and self.video_extraction_worker.isRunning():
            QtWidgets.QMessageBox.information(
                self,
                "Video extraction is still running",
                "Wait for video frame extraction to finish before starting reconstruction.",
            )
            return

        if len(self.selected_image_paths) < 2:
            QtWidgets.QMessageBox.warning(
                self,
                "Add more photographs",
                "Please upload at least two photographs with overlapping views of the same scene.",
            )
            return

        photo_records = []
        for image_path in self.selected_image_paths:
            key = str(image_path.resolve())
            record = dict(self.image_metadata.get(key) or {})
            record.setdefault("path", key)
            photo_records.append(record)

        photo_set_report = PhotoSetQualityAuditor.audit(photo_records)
        if not photo_set_report["can_reconstruct"]:
            details = "\n".join(photo_set_report.get("warnings", []))
            QtWidgets.QMessageBox.warning(
                self,
                "Photo set cannot be reconstructed",
                details or "At least two distinct, readable photographs are required.",
            )
            return

        if photo_set_report["status"] == "review":
            details = "\n".join(
                f"• {warning}" for warning in photo_set_report.get("warnings", [])
            )
            answer = QtWidgets.QMessageBox.question(
                self,
                "Review uploaded photographs",
                "CLEAR360 found issues that may reduce reconstruction quality:\n\n"
                f"{details}\n\nProceed with reconstruction anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return

        backend, backend_reason = resolve_reconstruction_backend()
        if backend == "openmvs" and len(self.selected_image_paths) < 6:
            backend = "native"
            backend_reason = (
                "built-in CLEAR360 engine selected automatically because this upload "
                "has fewer than six photos (COLMAP + OpenMVS needs at least six)"
            )

        self.btn_start.setEnabled(False)
        self.btn_add_photos.setEnabled(False)
        self.btn_add_video.setEnabled(False)
        self.btn_clear_photos.setEnabled(False)
        self.prog_bar.setValue(0)
        self.lbl_auto_engine.setText(f"Automatic engine: {backend_reason}")
        self.lbl_status.setText("Preparing automatic 3D reconstruction...")
        self.lbl_status.setStyleSheet("font-size: 10px; color: #38bdf8;")

        preset = str(self.combo_quality_preset.currentData() or "standard")
        self.lbl_auto_quality.setText(
            self.lbl_auto_quality.text() + f" · selected for this run: {preset.upper()}"
        )
        reference_distance = None

        import time
        self._recon_start_time = time.time()
        if not hasattr(self, "elapsed_timer"):
            self.elapsed_timer = QtCore.QTimer(self)
            self.elapsed_timer.setInterval(250)
            self.elapsed_timer.timeout.connect(self._update_elapsed_ui)
        self.elapsed_timer.start()

        self.worker = ReconstructionWorker(
            pipeline=self.pipeline,
            image_paths=self.selected_image_paths,
            quality_preset=preset,
            reference_distance_m=reference_distance,
            backend=backend,
            parent=self,
            photo_set_report=photo_set_report,
            video_imports=self.video_imports,
        )
        self.worker.progress.connect(self._update_progress_ui)
        self.worker.finished_success.connect(self._on_reconstruction_success)
        self.worker.failed.connect(self._on_reconstruction_failed)
        self.worker.start()

    def _update_elapsed_ui(self):
        if hasattr(self, "_recon_start_time") and self._recon_start_time > 0:
            import time
            elapsed = time.time() - self._recon_start_time
            dots = "." * (int(elapsed * 2) % 4)
            self.lbl_elapsed.setText(f"Elapsed: {elapsed:.1f} s {dots}")

    @QtCore.Slot(int, str)
    def _update_progress_ui(self, pct: int, msg: str):
        self.prog_bar.setValue(pct)
        self.lbl_status.setText(msg)

    @QtCore.Slot(dict)
    def _on_reconstruction_success(self, res: dict):
        if hasattr(self, "elapsed_timer") and self.elapsed_timer.isActive():
            self.elapsed_timer.stop()
        self.lbl_elapsed.setText("")
        self.btn_start.setEnabled(True)
        self.btn_add_photos.setEnabled(True)
        self.btn_add_video.setEnabled(True)
        self.btn_clear_photos.setEnabled(True)
        self.prog_bar.setValue(100)

        session_id = str(res.get("session_id", ""))
        # The desktop viewport can display the OpenMVS textured OBJ/atlas
        # directly; keep the GLB in the session for export and external viewers.
        mesh_path = str(res.get("mesh_viewer") or res.get("mesh_ply", ""))
        self.current_session_id = session_id

        result_report = res.get("report") or {}
        backend_label = result_report.get("backend") or (
            "COLMAP + OpenMVS" if res.get("mesh_glb") else "CLEAR360 Python"
        )
        preview_only = bool(result_report.get("preview_only", False))
        quality = result_report.get("mesh_quality", {})
        quality_status = quality.get("status", "not available")
        texture_status = quality.get("texture_status", "not_checked")
        texture_incomplete = texture_status == "atlas_mostly_black"
        quality_score = quality.get("score")
        quality_label = (
            f"Mesh QA: {quality_status.upper()} ({quality_score:.1f}/100)"
            if isinstance(quality_score, (int, float))
            else f"Mesh QA: {quality_status.upper()}"
        )
        photo_set = result_report.get("photo_set") or {}
        if texture_incomplete:
            quality_label += " · TEXTURE INCOMPLETE"
        if photo_set:
            quality_label += f" · Photo set: {str(photo_set.get('status', 'unknown')).upper()}"
        registration = result_report.get("registration") or {}
        calibration = (
            registration.get("camera_calibration")
            or result_report.get("camera_calibration")
            or {}
        )
        calibration_strategy = calibration.get("strategy")
        if calibration_strategy:
            quality_label += f" · Calibration: {calibration_strategy.replace('_', ' ').upper()}"
        overlap = (
            registration.get("camera_overlap")
            or result_report.get("camera_overlap")
            or {}
        )
        if overlap:
            overlap_status_value = overlap.get("status")
            if not overlap.get("available", False):
                overlap_status = "NOT AVAILABLE"
            elif overlap_status_value == "insufficient":
                overlap_status = "INSUFFICIENT"
            elif overlap_status_value == "disconnected":
                overlap_status = "REVIEW"
            else:
                overlap_status = "CONNECTED"
            quality_label += f" · Camera overlap: {overlap_status}"
        if result_report.get("surface_scope") == "reference_visible":
            quality_label = "Surface visible from the reference camera · " + quality_label
        failed_grade = result_report.get("reconstruction_grade") == "FAILED"
        if failed_grade:
            status_prefix = "Reconstruction failed quality checks"
        elif preview_only:
            quality_label += " · GEOMETRY PREVIEW ONLY — no refinement or texture"
            status_prefix = "Fast geometry preview generated — not a final textured asset"
        else:
            status_prefix = (
                "Reconstruction generated — TEXTURE INCOMPLETE"
                if texture_incomplete
                else "Reconstruction successful"
                if quality_status == "healthy"
                else "Reconstruction generated — QA review required"
            )
        self.lbl_status.setText(
            f"{status_prefix}. {backend_label} backend: {session_id}. {quality_label}."
        )
        status_color = (
            "#ef4444" if failed_grade
            else "#38bdf8" if preview_only
            else "#22c55e" if quality_status == "healthy"
            else "#eab308" if quality_status == "review"
            else "#ef4444" if quality_status == "poor"
            else "#38bdf8"
        )
        self.lbl_status.setStyleSheet(f"font-size: 10px; color: {status_color};")
        self._refresh_session_list()

        # Emit completion signal to open in 3D viewport
        self.reconstruction_completed.emit(session_id, mesh_path)

        if preview_only:
            dialog_title = "Fast Geometry Preview Ready"
            dialog_message = (
                f"Session: {session_id}\n\n"
                "A low-resolution geometry-only preview was generated and loaded. "
                "Mesh refinement and texture exports were intentionally skipped for speed. "
                "Review the shape and camera coverage, then run Standard for the final textured asset."
            )
        elif texture_incomplete:
            dialog_title = "Photogrammetry Generated — Texture Incomplete"
            dialog_message = (
                f"Session: {session_id}\n\n"
                "The geometry was reconstructed, but more than 90% of sampled diffuse-atlas "
                "texels are near-black. The model is loaded for inspection, but its photographic "
                "colour is incomplete. Review reconstruction_quality.json and the source photos; "
                "CLEAR360 has not recolored the dark pixels."
            )
        elif quality_status == "healthy":
            dialog_title = "Photogrammetry Complete"
            dialog_message = (
                f"3D reconstruction completed and passed mesh QA.\nSession: {session_id}\n\n"
                "The reconstructed scene has been loaded into the 3D viewer."
            )
        else:
            dialog_title = "Photogrammetry Generated — Review Required"
            dialog_message = (
                f"Session: {session_id}\n\n"
                f"Mesh QA status: {quality_status.upper()}. "
                "The model is loaded for inspection, but it has not passed the healthy-quality gate. "
                "Review reconstruction_quality.json and the pipeline diagnostics before treating it as complete."
            )
        QtWidgets.QMessageBox.information(self, dialog_title, dialog_message)

    @QtCore.Slot(str, str)
    def _on_reconstruction_failed(self, error_msg: str, tb_str: str):
        if hasattr(self, "elapsed_timer") and self.elapsed_timer.isActive():
            self.elapsed_timer.stop()
        self.lbl_elapsed.setText("")
        self.btn_start.setEnabled(True)
        self.btn_add_photos.setEnabled(True)
        self.btn_add_video.setEnabled(True)
        self.btn_clear_photos.setEnabled(True)
        self.prog_bar.setValue(0)

        # Uploaded images and extracted video frames are preserved!
        self.lbl_status.setText(f"Reconstruction failed: {error_msg}")
        self.lbl_status.setStyleSheet("font-size: 10px; color: #ef4444;")
        self._refresh_session_list()

        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setIcon(QtWidgets.QMessageBox.Warning)
        msg_box.setWindowTitle("Reconstruction Incomplete / Error")
        msg_box.setText(f"Photogrammetry reconstruction could not be completed:\n\n{error_msg}")
        msg_box.setInformativeText("Your uploaded photographs remain in the list. You can adjust the quality preset, add more overlapping photos, or retry.")
        if tb_str:
            msg_box.setDetailedText(tb_str)
        msg_box.exec()

    def _refresh_session_list(self):
        """Update sessions dropdown with all saved directories."""
        self.combo_sessions.blockSignals(True)
        self.combo_sessions.clear()
        sessions = self.session_manager.list_sessions()
        if not sessions:
            self.combo_sessions.addItem("No saved sessions", None)
            self.btn_open_scene.setEnabled(False)
            self.btn_view_report.setEnabled(False)
        else:
            for s in reversed(sessions):  # Most recent first
                self.combo_sessions.addItem(s, s)
            self.btn_open_scene.setEnabled(True)
            self.btn_view_report.setEnabled(True)
        self.combo_sessions.blockSignals(False)

    def _on_session_changed(self, index: int):
        sess_id = self.combo_sessions.currentData()
        self.current_session_id = sess_id

    def _on_open_scene_clicked(self):
        sess_id = self.combo_sessions.currentData()
        if sess_id:
            self.load_session_requested.emit(sess_id)

    def _on_view_report_clicked(self):
        sess_id = self.combo_sessions.currentData()
        if not sess_id:
            return
        report = self.session_manager.get_session_report(sess_id)
        if not report:
            QtWidgets.QMessageBox.information(self, "Report", f"No report.json found for {sess_id}.")
            return

        # Display formatted report
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Reconstruction Quality Report — {sess_id}")
        dlg.resize(600, 500)
        dlg_layout = QtWidgets.QVBoxLayout(dlg)

        txt = QtWidgets.QTextEdit()
        txt.setReadOnly(True)
        import json
        txt.setPlainText(json.dumps(report, indent=2))
        dlg_layout.addWidget(txt)

        btn_box = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
        btn_box.accepted.connect(dlg.accept)
        dlg_layout.addWidget(btn_box)
        dlg.exec()

    def _on_display_mode_clicked(self, mode: str):
        self.set_display_mode(mode)
        self.display_mode_changed.emit(mode)

    def set_display_mode(self, mode: str):
        active_style = "color: #ffffff; font-weight: bold; padding: 6px; border-radius: 4px;"
        inactive_style = "background-color: #334155; color: #cbd5e1; font-weight: bold; padding: 6px; border-radius: 4px;"

        is_tex = mode in ("textured", "texture")
        is_mesh = mode == "mesh"
        is_cloud = mode == "cloud"

        self.btn_view_tex.setChecked(is_tex)
        self.btn_view_mesh.setChecked(is_mesh)
        self.btn_view_cloud.setChecked(is_cloud)

        self.btn_view_tex.setStyleSheet(f"background-color: #10b981; {active_style}" if is_tex else inactive_style)
        self.btn_view_mesh.setStyleSheet(f"background-color: #8b5cf6; {active_style}" if is_mesh else inactive_style)
        self.btn_view_cloud.setStyleSheet(f"background-color: #0284c7; {active_style}" if is_cloud else inactive_style)
