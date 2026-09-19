"""cs2_video 身份聚类测试（Mock MediaPipe / onnxruntime，不依赖真实媒体文件）。

测试策略（同 test_blendshape_extract）：Mock 外部依赖 + ``OmegaConf.create()``，
任意环境可运行；纯数学部分（聚类、评估）用合成向量直接验证。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

from src.data import face_cluster as fc


# ---------------------------------------------------------------------------
# 工厂
# ---------------------------------------------------------------------------


def _cfg(**overrides: object) -> DictConfig:
    base: dict[str, object] = {
        "raw_root": "data/raw",
        "output_root": "data/context/cs2_video",
        "family_prefix": "cs2_video",
        "landmarker_model_path": "models/face_landmarker_v2_with_blendshapes.task",
        "recognition_model_path": "models/w600k_mbf.onnx",
        "max_num_faces": 5,
        "min_face_detection_confidence": 0.4,
        "frames_per_clip": 7,
        "upscale_below_height": 0,
        "letterbox_threshold": 12,
        "fallback_tiles": 3,
        "cos_threshold": 0.4,
        "montage_tile_px": 64,
        "montage_columns": 4,
    }
    base.update(overrides)
    return OmegaConf.create(base)


def _unit(seed: int, dim: int = 8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = rng.normal(size=dim).astype(np.float32)
    return vector / np.linalg.norm(vector)


def _perturb(base: np.ndarray, seed: int, scale: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vector = base + rng.normal(scale=scale, size=base.shape).astype(np.float32)
    return vector / np.linalg.norm(vector)


def _mix(base: np.ndarray, other: np.ndarray, weight: float) -> np.ndarray:
    """构造与 ``base`` 余弦相似度约为 ``weight`` 的新向量。"""
    vector = weight * base + np.sqrt(1 - weight**2) * other
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def _face(
    clip_id: str,
    embedding: np.ndarray,
    *,
    frame_index: int = 3,
    n_faces: int = 1,
    variant: str = fc.VARIANT_FULL,
) -> fc.ClipFace:
    face = np.zeros((fc.FACE_SIZE, fc.FACE_SIZE, 3), dtype=np.uint8)
    return fc.ClipFace(
        clip_id=clip_id,
        frame_index=frame_index,
        n_faces=n_faces,
        variant=variant,
        face=face,
        embedding=embedding.astype(np.float32),
    )


def _suffix(idx: int) -> str:
    return f"{idx:04d}"


def _same_partition(left: list[int], right: list[int]) -> bool:
    """两套标号是否描述同一划分（标号取值本身可以不同）。"""
    mapping: dict[int, int] = {}
    reverse: dict[int, int] = {}
    for a, b in zip(left, right, strict=True):
        if mapping.setdefault(a, b) != b or reverse.setdefault(b, a) != a:
            return False
    return True


# ---------------------------------------------------------------------------
# 抽帧与几何
# ---------------------------------------------------------------------------


def test_sample_frame_indices_均匀覆盖首末且去重():
    assert fc.sample_frame_indices(100, 5) == [0, 24, 49, 74, 99]
    assert fc.sample_frame_indices(3, 10) == [0, 1, 2]
    assert fc.sample_frame_indices(10, 1) == [0]
    assert fc.sample_frame_indices(0, 7) == []
    assert fc.sample_frame_indices(10, 0) == []


class _Point:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


def test_landmarks_to_points_输出五点像素坐标():
    landmarks = [_Point(0.5, 0.5) for _ in range(500)]
    landmarks[33] = _Point(0.4, 0.4)
    landmarks[133] = _Point(0.6, 0.4)
    landmarks[fc.NOSE_INDEX] = _Point(0.5, 0.6)
    points = fc.landmarks_to_points(landmarks, 200, 100)
    assert points.shape == (5, 2)
    assert points[0].tolist() == pytest.approx([100.0, 40.0])  # 左眼中心
    assert points[2].tolist() == pytest.approx([100.0, 60.0])  # 鼻尖


def test_face_area_pixels_随图像尺寸缩放():
    landmarks = [_Point(0.0, 0.0), _Point(0.4, 0.0), _Point(0.4, 0.2), _Point(0.0, 0.2)]
    assert fc.face_area_pixels(landmarks, 100, 100) == pytest.approx(800.0)
    assert fc.face_area_pixels(landmarks, 200, 100) == pytest.approx(1600.0)


def test_align_face_输出112x112():
    pytest.importorskip("cv2")
    image = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    aligned = fc.align_face(image, fc.FACE_TEMPLATE.copy())
    assert aligned is not None
    assert aligned.shape == (fc.FACE_SIZE, fc.FACE_SIZE, 3)


# ---------------------------------------------------------------------------
# 级联检测
# ---------------------------------------------------------------------------


def _landmarks(scale: float = 0.2) -> list[_Point]:
    """构造一组归一化关键点（外接框边长 ``scale``）。"""
    points = [_Point(0.5, 0.5) for _ in range(500)]
    points[33] = _Point(0.5 - scale / 2, 0.5 - scale / 2)
    points[133] = _Point(0.5 - scale / 2, 0.5 + scale / 2)
    points[362] = _Point(0.5 + scale / 2, 0.5 - scale / 2)
    points[263] = _Point(0.5 + scale / 2, 0.5 + scale / 2)
    return points


def _mock_landmarker(per_call: list[list[list[_Point]]]) -> mock.MagicMock:
    """按调用次序返回人脸列表（每次 detect 消费一项）。"""
    results = []
    for faces in per_call:
        result = mock.MagicMock()
        result.face_landmarks = faces
        results.append(result)
    landmarker = mock.MagicMock()
    landmarker.detect.side_effect = results
    return landmarker


def test_detect_largest_face_整帧命中():
    pytest.importorskip("cv2")
    landmarker = _mock_landmarker([[_landmarks(0.3), _landmarks(0.1)]])
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    hit = fc.detect_largest_face(landmarker, frame, upscale_below_height=0)
    assert hit is not None
    _, n_faces, _, variant = hit
    assert (n_faces, variant) == (2, fc.VARIANT_FULL)


def test_detect_largest_face_裁黑边命中():
    pytest.importorskip("cv2")
    landmarker = _mock_landmarker([[], [_landmarks(0.4)]])
    frame = np.zeros((480, 1920, 3), dtype=np.uint8)
    frame[:, 800:1120] = 200  # 中间一条竖屏内容，两侧黑边
    hit = fc.detect_largest_face(landmarker, frame, upscale_below_height=0)
    assert hit is not None
    assert hit[3] == fc.VARIANT_LETTERBOX


def test_detect_largest_face_分块回退():
    pytest.importorskip("cv2")
    landmarker = _mock_landmarker([[], [], [_landmarks(0.5)]])
    frame = np.zeros((300, 1920, 3), dtype=np.uint8)
    frame[:, 800:1120] = 200
    hit = fc.detect_largest_face(
        landmarker, frame, fallback_tiles=3, upscale_below_height=0
    )
    assert hit is not None
    assert hit[3] == fc.VARIANT_TILE


def test_detect_largest_face_全失败返回None():
    pytest.importorskip("cv2")
    landmarker = _mock_landmarker([[], [], [], [], []])
    frame = np.full((300, 300, 3), 100, dtype=np.uint8)
    assert (
        fc.detect_largest_face(
            landmarker, frame, fallback_tiles=3, upscale_below_height=0
        )
        is None
    )


# ---------------------------------------------------------------------------
# 嵌入
# ---------------------------------------------------------------------------


def test_arcface_embedding_归一化():
    pytest.importorskip("cv2")
    session = mock.MagicMock()
    session.get_inputs.return_value = [mock.MagicMock()]
    session.run.return_value = [np.array([[3.0, 4.0] + [0.0] * 510], dtype=np.float32)]
    vector = fc.arcface_embedding(session, np.zeros((112, 112, 3), dtype=np.uint8))
    assert vector.shape == (fc.EMBEDDING_DIM,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-5)


def test_create_embedding_session_关闭onnxruntime遥测(mocker: mock.MagicMock):
    """⛔ 回归：创建会话前必须设 ORT_DISABLE_TELEMETRY，否则 CWD 会多出 `:memory:.ses`。"""
    mocker.patch.dict("os.environ", {}, clear=True)
    mocker.patch("os.path.isfile", return_value=True)
    fake_ort = mock.MagicMock()
    mocker.patch.dict("sys.modules", {"onnxruntime": fake_ort})
    fc.create_embedding_session(_cfg())
    assert fc.os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    fake_ort.InferenceSession.assert_called_once()


def test_create_embedding_session_模型缺失报错(mocker: mock.MagicMock):
    mocker.patch("os.path.isfile", return_value=False)
    with pytest.raises(FileNotFoundError, match="ArcFace"):
        fc.create_embedding_session(_cfg())


def test_embed_clip_取面积最大的人脸并记录变体(mocker: mock.MagicMock, tmp_path: Path):
    """同一片段多帧取「像素面积最大」的人脸，并记录命中变体与人脸数。"""
    pytest.importorskip("cv2")
    clip = tmp_path / "cs2_video_0001_0002"
    clip.mkdir()
    (clip / "video.mp4").write_bytes(b"")

    capture = mock.MagicMock()
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)
    capture.read.side_effect = [(True, frame.copy()) for _ in range(10)] + [
        (False, None)
    ]
    capture.get.return_value = 10
    mocker.patch("cv2.VideoCapture", return_value=capture)
    mocker.patch.object(
        fc, "align_face", return_value=np.zeros((fc.FACE_SIZE,) * 2 + (3,), np.uint8)
    )
    mocker.patch.object(
        fc, "arcface_embedding", return_value=np.ones(fc.EMBEDDING_DIM, np.float32)
    )

    # 7 次抽帧：前 6 次小脸（0.1），最后一次大脸（0.5）且同帧两张脸
    per_call = [[_landmarks(0.1)] for _ in range(6)] + [
        [_landmarks(0.5), _landmarks(0.5)]
    ]
    result = fc.embed_clip(
        clip,
        landmarker=_mock_landmarker(per_call),
        session=mock.MagicMock(),
        frames_per_clip=7,
        cfg=_cfg(),
    )
    assert result is not None
    assert result.clip_id == "cs2_video_0001_0002"
    assert result.n_faces == 2
    assert result.variant == fc.VARIANT_FULL


def test_embed_clip_无脸返回None(mocker: mock.MagicMock, tmp_path: Path):
    pytest.importorskip("cv2")
    clip = tmp_path / "cs2_video_0001_0003"
    clip.mkdir()
    (clip / "video.mp4").write_bytes(b"")
    capture = mock.MagicMock()
    capture.read.side_effect = [(True, np.zeros((480, 640, 3), np.uint8))] * 10
    capture.get.return_value = 10
    mocker.patch("cv2.VideoCapture", return_value=capture)
    assert (
        fc.embed_clip(
            clip,
            landmarker=_mock_landmarker([[] for _ in range(50)]),
            session=mock.MagicMock(),
            frames_per_clip=2,
            cfg=_cfg(upscale_below_height=0, fallback_tiles=1),
        )
        is None
    )


def test_embed_clip_视频缺失报错(tmp_path: Path):
    clip = tmp_path / "cs2_video_0001_0004"
    clip.mkdir()
    with pytest.raises(fc.FaceClusterError, match="视频不存在"):
        fc.embed_clip(
            clip,
            landmarker=mock.MagicMock(),
            session=mock.MagicMock(),
            frames_per_clip=1,
            cfg=_cfg(),
        )


# ---------------------------------------------------------------------------
# npz 缓存
# ---------------------------------------------------------------------------


def test_embeddings_缓存往返一致(tmp_path: Path):
    family = fc.FamilyEmbeddings(
        family_id="cs2_video_0001",
        faces=(
            _face("cs2_video_0001_0001", _unit(1), variant=fc.VARIANT_LETTERBOX),
            _face("cs2_video_0001_0002", _unit(2), n_faces=2),
        ),
        unembedded=("cs2_video_0001_0003",),
    )
    path = tmp_path / "cs2_video_0001.npz"
    fc.save_embeddings(path, family)
    loaded = fc.load_embeddings(path, "cs2_video_0001")
    assert [item.clip_id for item in loaded.faces] == [
        "cs2_video_0001_0001",
        "cs2_video_0001_0002",
    ]
    assert loaded.faces[0].variant == fc.VARIANT_LETTERBOX
    assert loaded.faces[1].n_faces == 2
    assert loaded.unembedded == ("cs2_video_0001_0003",)
    np.testing.assert_allclose(loaded.embeddings, family.embeddings, atol=1e-6)
    assert loaded.n_clips == 3


def test_embeddings_空家族返回零矩阵(tmp_path: Path):
    family = fc.FamilyEmbeddings(family_id="f", faces=(), unembedded=("a",))
    path = tmp_path / "f.npz"
    fc.save_embeddings(path, family)
    loaded = fc.load_embeddings(path, "f")
    assert loaded.embeddings.shape == (0, fc.EMBEDDING_DIM)
    assert loaded.n_clips == 1


def test_scan_clip_dirs_按序号升序且只取目录(tmp_path: Path):
    for name in ("cs2_video_0007_0010", "cs2_video_0007_0002", "cs2_video_0008_0001"):
        (tmp_path / name).mkdir()
    (tmp_path / "cs2_video_0007_0002.txt").write_text("x", encoding="utf-8")
    names = [path.name for path in fc.scan_clip_dirs(tmp_path, "cs2_video_0007")]
    assert names == ["cs2_video_0007_0002", "cs2_video_0007_0010"]


# ---------------------------------------------------------------------------
# 聚类
# ---------------------------------------------------------------------------


def test_cosine_distance_matrix_性质():
    embeddings = np.stack([_unit(1, 64), _unit(1, 64), _unit(2, 64)])
    distance = fc.cosine_distance_matrix(embeddings)
    np.testing.assert_allclose(np.diag(distance), 0.0, atol=1e-9)
    np.testing.assert_allclose(distance, distance.T, atol=1e-9)
    assert distance[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert distance[0, 2] > 0.5  # 64 维随机单位向量近似正交
    assert fc.cosine_distance_matrix(np.zeros((0, 8))).shape == (0, 0)


def test_average_linkage_同人合并异人分开():
    base_a, base_b = _unit(10), _unit(20)
    embeddings = np.stack(
        [_perturb(base_a, i, 0.01) for i in range(4)]
        + [_perturb(base_b, i, 0.01) for i in range(4)]
    )
    labels = fc.average_linkage_clusters(embeddings, cos_threshold=0.4)
    assert len(set(labels)) == 2
    assert len(set(labels[:4])) == 1
    assert len(set(labels[4:])) == 1


def test_average_linkage_阈值越高越碎():
    base = _unit(30)
    embeddings = np.stack([_perturb(base, i, 0.35) for i in range(6)])
    lenient = len(set(fc.average_linkage_clusters(embeddings, cos_threshold=0.2)))
    strict = len(set(fc.average_linkage_clusters(embeddings, cos_threshold=0.95)))
    assert lenient <= strict
    assert strict == 6


def test_average_linkage_边界情况():
    assert fc.average_linkage_clusters(np.zeros((0, 8)), cos_threshold=0.4) == []
    assert fc.average_linkage_clusters(np.stack([_unit(1)]), cos_threshold=0.4) == [0]
    # 阈值 1.0 → 「距离严格小于 0 才合并」→ 谁都不合并
    embeddings = np.stack([_unit(1), _unit(2)])
    assert len(set(fc.average_linkage_clusters(embeddings, cos_threshold=1.0))) == 2
    # 阈值 -1.0 → 阈值距离 2.0，全部合并
    assert len(set(fc.average_linkage_clusters(embeddings, cos_threshold=-1.0))) == 1


def test_average_linkage_与sklearn一致():
    """与 sklearn 平均链接 + 余弦距离在同阈值下给出同一套划分（不引入直接依赖）。"""
    sklearn = pytest.importorskip("sklearn.cluster")
    rng = np.random.default_rng(7)
    embeddings = rng.normal(size=(24, 16)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    for threshold in (0.3, 0.5, 0.7):
        ours = fc.average_linkage_clusters(embeddings, cos_threshold=threshold)
        reference = sklearn.AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=1 - threshold,
            metric="cosine",
            linkage="average",
        ).fit(embeddings)
        assert _same_partition(ours, [int(item) for item in reference.labels_]), (
            threshold
        )


def test_build_clusters_按簇大小与序号排序():
    base_a, base_b = _unit(11), _unit(12)
    faces = tuple(
        [
            _face(f"cs2_video_0002_{_suffix(i)}", _perturb(base_a, i, 0.01))
            for i in range(1, 4)
        ]
    ) + (_face("cs2_video_0002_0004", _perturb(base_b, 1, 0.01)),)
    family = fc.FamilyEmbeddings("cs2_video_0002", faces, ())
    clusters = fc.build_clusters(family, cos_threshold=0.4)
    assert [len(cluster.clip_ids) for cluster in clusters] == [3, 1]
    assert clusters[0].clip_ids[0].endswith("0001")
    assert [cluster.cluster_id for cluster in clusters] == [0, 1]


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------


def test_evaluate_clusters_零混人且上限100():
    clip_ids = ["cs2_video_0003_0001", "cs2_video_0003_0002", "cs2_video_0003_0003"]
    labels = {"0001": "甲", "0002": "甲", "0003": "乙"}
    evaluation = fc.evaluate_clusters([0, 0, 1], clip_ids, labels)
    assert (evaluation.n_mixed_clusters, evaluation.n_mixed_clips) == (0, 0)
    assert evaluation.naming_ceiling == pytest.approx(1.0)
    assert evaluation.n_clusters == 2
    assert evaluation.n_labeled == 3


def test_evaluate_clusters_混人簇被计数():
    clip_ids = ["cs2_video_0003_0001", "cs2_video_0003_0002"]
    evaluation = fc.evaluate_clusters([0, 0], clip_ids, {"0001": "甲", "0002": "乙"})
    assert evaluation.n_mixed_clusters == 1
    assert evaluation.n_mixed_clips == 2
    assert evaluation.naming_ceiling == pytest.approx(0.5)
    assert evaluation.mixed_detail[0]["composition"] == {"甲": 1, "乙": 1}


def test_evaluate_clusters_碎片化与未知折叠():
    clip_ids = [f"cs2_video_0003_{_suffix(i)}" for i in range(1, 4)]
    labels = {"0001": "未知1", "0002": "未知2", "0003": "未知3"}
    collapsed = fc.evaluate_clusters([0, 1, 2], clip_ids, labels)
    assert collapsed.fragmentation_mean == pytest.approx(3.0)  # 一个身份碎成 3 簇
    strict = fc.evaluate_clusters([0, 1, 2], clip_ids, labels, collapse_unknown=False)
    assert strict.fragmentation_mean == pytest.approx(1.0)


def test_evaluate_clusters_未标注片段被忽略():
    clip_ids = ["cs2_video_0003_0001", "cs2_video_0003_0002"]
    evaluation = fc.evaluate_clusters([0, 1], clip_ids, {"0001": "甲"})
    assert evaluation.n_labeled == 1
    assert evaluation.n_embedded == 2
    assert evaluation.naming_ceiling == pytest.approx(1.0)


def test_load_labels_读文件(tmp_path: Path):
    path = tmp_path / "labels.json"
    path.write_text('{"cs2_video_0002": {"0001": "王多鱼"}}', encoding="utf-8")
    assert fc.load_labels(path) == {"cs2_video_0002": {"0001": "王多鱼"}}
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(fc.FaceClusterError, match="格式"):
        fc.load_labels(path)


# ---------------------------------------------------------------------------
# 拼图
# ---------------------------------------------------------------------------


def test_write_montage_生成拼图(tmp_path: Path):
    cv2 = pytest.importorskip("cv2")
    faces = [_face(f"cs2_video_0004_{_suffix(i)}", _unit(i)) for i in range(1, 6)]
    path = fc.write_montage(
        faces,
        tmp_path / "cluster_00.jpg",
        title="cs2_video_0004 cluster 0",
        tile_px=32,
        columns=2,
        labels={"0001": "甲"},
    )
    assert path.is_file()
    image = cv2.imread(str(path))
    assert image is not None
    assert image.shape[:2] == (34 + 3 * 32, 64)


def test_write_montage_空输入报错(tmp_path: Path):
    with pytest.raises(fc.FaceClusterError, match="至少一张人脸"):
        fc.write_montage([], tmp_path / "x.jpg", title="t")


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------


def test_run_embed_命中缓存跳过(mocker: mock.MagicMock, tmp_path: Path):
    out_root = tmp_path / "out"
    family = fc.FamilyEmbeddings(
        "cs2_video_0005", (_face("cs2_video_0005_0001", _unit(1)),), ()
    )
    fc.save_embeddings(out_root / fc.EMBEDDINGS_DIRNAME / "cs2_video_0005.npz", family)
    landmarker = mocker.patch.object(fc, "create_landmarker")
    results = fc.run_embed(
        ["cs2_video_0005"], cfg=_cfg(), raw_root=tmp_path, out_root=out_root
    )
    assert len(results["cs2_video_0005"].faces) == 1
    landmarker.assert_not_called()


def test_run_cluster_写出清单与拼图(tmp_path: Path):
    pytest.importorskip("cv2")
    out_root = tmp_path / "out"
    base = _unit(41)
    family = fc.FamilyEmbeddings(
        "cs2_video_0006",
        tuple(
            _face(f"cs2_video_0006_{_suffix(i)}", _perturb(base, i, 0.01))
            for i in range(1, 4)
        ),
        ("cs2_video_0006_0009",),
    )
    fc.save_embeddings(out_root / fc.EMBEDDINGS_DIRNAME / "cs2_video_0006.npz", family)
    entries = fc.run_cluster(
        ["cs2_video_0006"], cfg=_cfg(), out_root=out_root, cos_threshold=0.4
    )
    entry = entries["cs2_video_0006"]
    assert entry["n_embedded"] == 3
    assert entry["unembedded_clips"] == ["cs2_video_0006_0009"]
    assert entry["clusters"][0]["name"] == ""  # 待人工命名
    assert (out_root / entry["clusters"][0]["montage"]).is_file()
    payload = json.loads((out_root / fc.CLUSTER_JSON_FILENAME).read_text("utf-8"))
    assert payload["cs2_video_0006"]["n_clusters"] == entry["n_clusters"]
    report = json.loads((out_root / fc.CLUSTER_REPORT_FILENAME).read_text("utf-8"))
    assert report["cs2_video_0006"]["variants"] == {fc.VARIANT_FULL: 3}


def test_run_cluster_缺缓存时跳过(tmp_path: Path):
    entries = fc.run_cluster(
        ["cs2_video_9999"],
        cfg=_cfg(),
        out_root=tmp_path,
        cos_threshold=0.4,
        write_montages=False,
    )
    assert entries == {}


def test_run_cluster_不覆盖其它家族(tmp_path: Path):
    """⛔ 回归：按子集处理时禁止整文件覆盖（2026-09-16 真实事故）。"""
    out_root = tmp_path / "out"
    out_root.mkdir(parents=True)
    (out_root / fc.CLUSTER_JSON_FILENAME).write_text(
        json.dumps({"cs2_video_0001": {"n_clusters": 3}}, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_root / fc.CLUSTER_REPORT_FILENAME).write_text(
        json.dumps({"cs2_video_0001": {"n_clusters": 3}}, ensure_ascii=False),
        encoding="utf-8",
    )
    family = fc.FamilyEmbeddings(
        "cs2_video_0002", (_face("cs2_video_0002_0001", _unit(1)),), ()
    )
    fc.save_embeddings(out_root / fc.EMBEDDINGS_DIRNAME / "cs2_video_0002.npz", family)
    entries = fc.run_cluster(
        ["cs2_video_0002"],
        cfg=_cfg(),
        out_root=out_root,
        cos_threshold=0.4,
        write_montages=False,
    )
    assert set(entries) == {"cs2_video_0001", "cs2_video_0002"}
    assert entries["cs2_video_0001"] == {"n_clusters": 3}
    payload = json.loads((out_root / fc.CLUSTER_JSON_FILENAME).read_text("utf-8"))
    assert set(payload) == {"cs2_video_0001", "cs2_video_0002"}
    report = json.loads((out_root / fc.CLUSTER_REPORT_FILENAME).read_text("utf-8"))
    assert set(report) == {"cs2_video_0001", "cs2_video_0002"}


def test_merge_json_保留既有键(tmp_path: Path):
    path = tmp_path / "x.json"
    fc.merge_json(path, {"a": 1})
    fc.merge_json(path, {"b": 2})
    assert json.loads(path.read_text("utf-8")) == {"a": 1, "b": 2}


def test_run_evaluate_扫描多阈值(tmp_path: Path):
    out_root = tmp_path / "out"
    base = _unit(51, 64)
    # 两条片段余弦相似度 ≈0.7：0.4 阈值下合并，0.9 阈值下分开
    similar = _mix(base, _unit(52, 64), 0.7)
    family = fc.FamilyEmbeddings(
        "cs2_video_0007",
        (
            _face("cs2_video_0007_0001", base),
            _face("cs2_video_0007_0002", similar),
        ),
        (),
    )
    fc.save_embeddings(out_root / fc.EMBEDDINGS_DIRNAME / "cs2_video_0007.npz", family)
    results = fc.run_evaluate(
        ["cs2_video_0007"],
        out_root=out_root,
        cos_thresholds=(0.4, 0.9),
        labels={"cs2_video_0007": {"0001": "甲", "0002": "甲"}},
    )
    thresholds = results["cs2_video_0007"]["thresholds"]
    assert set(thresholds) == {"0.40", "0.90"}
    assert thresholds["0.40"]["n_clusters"] == 1
    assert thresholds["0.90"]["n_clusters"] == 2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_evaluate_需要labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(
        "face_cluster:\n"
        f"  raw_root: {tmp_path}\n"
        f"  output_root: {tmp_path}\n"
        "  cos_threshold: 0.4\n",
        encoding="utf-8",
    )
    with mock.patch("sys.argv", ["face_cluster", "evaluate", "--cfg", str(cfg_path)]):
        with pytest.raises(SystemExit) as excinfo:
            fc.main()
    assert excinfo.value.code == 1
    assert "需要 --labels" in capsys.readouterr().err


def test_cli_配置文件缺失(capsys: pytest.CaptureFixture[str]) -> None:
    with mock.patch(
        "sys.argv", ["face_cluster", "embed", "--cfg", "/nonexistent.yaml"]
    ):
        with pytest.raises(SystemExit) as excinfo:
            fc.main()
    assert excinfo.value.code == 1
    assert "配置文件不存在" in capsys.readouterr().err


def test_all_family_ids_去重排序(tmp_path: Path):
    for name in ("cs2_video_0002_0001", "cs2_video_0001_0003", "cs2_video_0001_0001"):
        (tmp_path / name).mkdir()
    (tmp_path / "cs2_video_0001_notes").mkdir()  # 非片段目录（无数字后缀）
    assert fc._all_family_ids(tmp_path, "cs2_video") == [
        "cs2_video_0001",
        "cs2_video_0002",
    ]


# ---------------------------------------------------------------------------
# 截图导出（无剧本家族 → 网页端 AI 路线）
# ---------------------------------------------------------------------------


def _make_tiny_video(path: Path, *, seconds: float = 1.0, rate: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={seconds}:size=64x48:rate={rate}",
            "-pix_fmt",
            "yuv420p",
            "-y",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_截图导出_按主脸帧与兜底(tmp_path: Path, mocker: mock.MagicMock):
    """有嵌入缓存的片段走「主脸帧」，没有的走「时长 90%」兜底。"""
    raw_root = tmp_path / "raw"
    for suffix in ("0001", "0002"):
        folder = raw_root / f"f_{suffix}"
        folder.mkdir(parents=True)
        (folder / "video.mp4").write_bytes(b"")
    out_root = tmp_path / "out"
    family = fc.FamilyEmbeddings(
        "f",
        faces=(_face("f_0001", _unit(1), frame_index=7),),
        unembedded=("f_0002",),
    )
    fc.save_embeddings(out_root / fc.EMBEDDINGS_DIRNAME / "f.npz", family)
    by_index = mocker.patch.object(fc, "extract_still_by_index")
    by_ratio = mocker.patch.object(fc, "extract_still_at_ratio")

    manifest = fc.export_stills(
        ["f"], raw_root=raw_root, out_root=out_root, into=tmp_path / "stills"
    )
    assert manifest["f"]["n_clips"] == 2
    assert manifest["f"]["from_face_frame"] == 1
    assert manifest["f"]["clips"]["f_0001"]["source"] == "face"
    assert manifest["f"]["clips"]["f_0001"]["frame_index"] == 7
    assert manifest["f"]["clips"]["f_0002"]["source"] == "tail"
    by_index.assert_called_once()
    assert by_index.call_args.args[2] == 7  # 帧号传对
    by_ratio.assert_called_once()
    # manifest 落盘
    saved = json.loads(
        (tmp_path / "stills" / fc.STILLS_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    assert set(saved["f"]["clips"]) == {"f_0001", "f_0002"}


def test_截图导出_已存在则跳过(tmp_path: Path, mocker: mock.MagicMock):
    raw_root = tmp_path / "raw"
    (raw_root / "f_0001").mkdir(parents=True)
    (raw_root / "f_0001" / "video.mp4").write_bytes(b"")
    stills = tmp_path / "stills" / "f"
    stills.mkdir(parents=True)
    (stills / "f_0001.jpg").write_bytes(b"x")
    mocker.patch.object(fc, "extract_still_at_ratio")
    manifest = fc.export_stills(
        ["f"], raw_root=raw_root, out_root=tmp_path / "out", into=tmp_path / "stills"
    )
    assert manifest["f"]["clips"]["f_0001"]["cached"] is True
    fc.extract_still_at_ratio.assert_not_called()  # type: ignore[attr-defined]


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe 不可用",
)
def test_截图导出_真实ffmpeg产出文件(tmp_path: Path):
    """真实调用：按帧号抽帧、按比例兜底，且裁掉信箱黑边。"""
    raw_root = tmp_path / "raw"
    video = raw_root / "f_0001" / "video.mp4"
    _make_tiny_video(video, seconds=1.0, rate=10)
    stills = tmp_path / "stills"
    manifest = fc.export_stills(
        ["f"], raw_root=raw_root, out_root=tmp_path / "out", into=stills
    )
    path = Path(manifest["f"]["clips"]["f_0001"]["file"])
    assert path.is_file() and path.stat().st_size > 0
    cv2 = pytest.importorskip("cv2")
    image = cv2.imread(str(path))
    assert image is not None and image.shape[2] == 3


def test_截图导出_裁掉信箱黑边(tmp_path: Path):
    import cv2

    frame = np.zeros((200, 600, 3), dtype=np.uint8)
    frame[:, 250:350] = 200  # 中间一条竖屏内容，两侧黑边
    path = tmp_path / "still.jpg"
    cv2.imwrite(str(path), frame)
    fc._crop_still_in_place(path)
    cropped = cv2.imread(str(path))
    assert cropped is not None
    assert cropped.shape[1] < 600  # 黑边被裁掉
