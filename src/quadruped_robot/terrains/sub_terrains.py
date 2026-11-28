from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import trimesh

if TYPE_CHECKING:
    from .sub_terrains_cfg import MeshEarthquakeDebrisTerrainCfg


def _create_quad_prism(quad_xy: np.ndarray, z_top: float, z_bot: float) -> trimesh.Trimesh:
    """Tạo khối lăng trụ tứ giác 3D kín (8 đỉnh, 12 tam giác) từ 4 đỉnh đáy ngược chiều kim đồng hồ."""
    top_verts = np.column_stack([quad_xy, np.full(4, z_top, dtype=np.float64)])
    bot_verts = np.column_stack([quad_xy, np.full(4, z_bot, dtype=np.float64)])
    vertices = np.vstack([top_verts, bot_verts])
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # Mặt trên (+Z)
            [4, 6, 5], [4, 7, 6],  # Mặt đáy (-Z)
            [0, 4, 5], [0, 5, 1],  # Cạnh 0-1
            [1, 5, 6], [1, 6, 2],  # Cạnh 1-2
            [2, 6, 7], [2, 7, 3],  # Cạnh 2-3
            [3, 7, 4], [3, 4, 0],  # Cạnh 3-0
        ],
        dtype=np.int64,
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def mesh_earthquake_debris_terrain(
    difficulty: float, cfg: MeshEarthquakeDebrisTerrainCfg,
) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Sinh địa hình đống đổ nát động đất 3D: nền nứt gãy + tấm bê tông vỡ/nứt đôi + dầm gác + gạch vụn."""
    rng = np.random.default_rng()
    meshes: list[trimesh.Trimesh] = []

    width, length = cfg.size[0], cfg.size[1]
    cx, cy = 0.5 * width, 0.5 * length
    half_platform = 0.5 * cfg.platform_width

    # Tham số tăng dần theo difficulty (0.0 -> 1.0)
    crack_width = cfg.crack_width_range[0] + difficulty * (
        cfg.crack_width_range[1] - cfg.crack_width_range[0]
    )
    crack_depth = cfg.crack_depth_range[0] + difficulty * (
        cfg.crack_depth_range[1] - cfg.crack_depth_range[0]
    )
    max_heave = cfg.ground_heave_range[0] + difficulty * (
        cfg.ground_heave_range[1] - cfg.ground_heave_range[0]
    )
    num_slabs = int(cfg.num_slabs_range[0] + difficulty * (cfg.num_slabs_range[1] - cfg.num_slabs_range[0]))
    max_tilt = np.deg2rad(
        cfg.max_tilt_deg_range[0] + difficulty * (cfg.max_tilt_deg_range[1] - cfg.max_tilt_deg_range[0])
    )
    max_z_offset = cfg.max_height_range[0] + difficulty * (cfg.max_height_range[1] - cfg.max_height_range[0])

    # 1. Tạo lớp đáy dưới khe nứt và mạng lưới mảng nền bị nứt gãy (Fractured Ground Fissures)
    sub_thickness = 0.15
    sub_floor = trimesh.creation.box(extents=[width, length, sub_thickness])
    sub_floor.apply_translation([cx, cy, -crack_depth - 0.5 * sub_thickness])
    meshes.append(sub_floor)

    nx, ny = cfg.ground_grid_size
    cell_w, cell_l = width / nx, length / ny
    xs = np.linspace(0.0, width, nx + 1)
    ys = np.linspace(0.0, length, ny + 1)
    grid_pts = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)

    # Làm méo các đỉnh lưới bên trong để tạo đường nứt gãy tự nhiên (giữ biên ngoài phẳng)
    jitter_x = rng.uniform(-0.30 * cell_w, 0.30 * cell_w, size=(nx + 1, ny + 1))
    jitter_y = rng.uniform(-0.30 * cell_l, 0.30 * cell_l, size=(nx + 1, ny + 1))
    jitter_x[0, :] = jitter_x[-1, :] = 0.0
    jitter_y[:, 0] = jitter_y[:, -1] = 0.0
    grid_pts[..., 0] += jitter_x
    grid_pts[..., 1] += jitter_y

    half_gap = 0.5 * crack_width
    for i in range(nx):
        for j in range(ny):
            quad = np.array(
                [
                    grid_pts[i, j],
                    grid_pts[i + 1, j],
                    grid_pts[i + 1, j + 1],
                    grid_pts[i, j + 1],
                ],
                dtype=np.float64,
            )
            centroid = quad.mean(axis=0)
            in_spawn = (abs(centroid[0] - cx) < half_platform) and (abs(centroid[1] - cy) < half_platform)

            if in_spawn:
                # Giữ vùng spawn trung tâm phẳng và khít để robot đứng vững lúc khởi tạo
                z_top = 0.0
            else:
                z_top = float(rng.uniform(-max_heave, max_heave))
                for k in range(4):
                    vec = centroid - quad[k]
                    dist = float(np.linalg.norm(vec))
                    if dist > 1e-6:
                        shift = min(0.45 * dist, half_gap * np.sqrt(2.0))
                        delta = vec * (shift / dist)
                        # Giữ nguyên các cạnh nằm trên biên ngoài của ô lớn (0 hoặc width/length)
                        if 1e-5 < quad[k, 0] < width - 1e-5:
                            quad[k, 0] += delta[0]
                        if 1e-5 < quad[k, 1] < length - 1e-5:
                            quad[k, 1] += delta[1]

            meshes.append(_create_quad_prism(quad, z_top=z_top, z_bot=-crack_depth))

    def is_in_spawn_zone(px: float, py: float, margin: float = 0.4) -> bool:
        return (abs(px - cx) < half_platform + margin) and (abs(py - cy) < half_platform + margin)

    # 2. Sinh các tấm bê tông vỡ nghiêng, chồng chéo hoặc nứt đôi (Fractured & Split Slabs)
    for _ in range(num_slabs):
        sx = rng.uniform(0.5, 1.3)
        sy = rng.uniform(0.5, 1.3)
        sz = rng.uniform(0.06, 0.14)

        px = rng.uniform(0.6, width - 0.6)
        py = rng.uniform(0.6, length - 0.6)
        if is_in_spawn_zone(px, py, margin=0.5):
            continue

        rx = rng.uniform(-max_tilt, max_tilt)
        ry = rng.uniform(-max_tilt, max_tilt)
        rz = rng.uniform(0.0, 2.0 * np.pi)
        base_tf = trimesh.transformations.euler_matrix(rx, ry, rz)
        base_tf[:3, 3] = [px, py, rng.uniform(0.0, max_z_offset)]

        if rng.random() < cfg.split_slab_prob and sx > 0.7:
            # Tách tấm bê tông thành 2 mảnh có khe nứt ở giữa và độ gập góc lệch nhau
            split_ratio = rng.uniform(0.35, 0.65)
            w1 = sx * split_ratio - 0.5 * crack_width
            w2 = sx * (1.0 - split_ratio) - 0.5 * crack_width

            for part_w, offset_x in [(w1, -0.5 * (sx - w1)), (w2, 0.5 * (sx - w2))]:
                part = trimesh.creation.box(extents=[part_w, sy, sz])
                local_tilt = trimesh.transformations.euler_matrix(
                    rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), 0.0
                )
                local_tilt[0, 3] = offset_x
                part.apply_transform(base_tf @ local_tilt)
                meshes.append(part)
        else:
            slab = trimesh.creation.box(extents=[sx, sy, sz])
            slab.apply_transform(base_tf)
            meshes.append(slab)

    # 3. Sinh các thanh dầm / cột bê tông đổ gác chéo (Fallen Beams)
    num_beams = int(cfg.num_beams_range[0] + difficulty * (cfg.num_beams_range[1] - cfg.num_beams_range[0]))
    for _ in range(num_beams):
        beam_len = rng.uniform(1.0, 2.2)
        beam_w = rng.uniform(0.10, 0.18)
        beam_h = rng.uniform(0.10, 0.18)

        px = rng.uniform(0.8, width - 0.8)
        py = rng.uniform(0.8, length - 0.8)
        if is_in_spawn_zone(px, py, margin=0.6):
            continue

        beam = trimesh.creation.box(extents=[beam_len, beam_w, beam_h])
        rx = rng.uniform(-0.2, 0.2)
        ry = rng.uniform(-max_tilt, max_tilt)
        rz = rng.uniform(0.0, 2.0 * np.pi)
        beam.apply_transform(trimesh.transformations.euler_matrix(rx, ry, rz))
        beam.apply_translation([px, py, rng.uniform(0.03, max_z_offset + 0.05)])
        meshes.append(beam)

    # 4. Rải các khối gạch đá vụn nhỏ (Rubble Chunks)
    num_rubble = int(cfg.num_rubble_range[0] + difficulty * (cfg.num_rubble_range[1] - cfg.num_rubble_range[0]))
    for _ in range(num_rubble):
        px = rng.uniform(0.3, width - 0.3)
        py = rng.uniform(0.3, length - 0.3)
        if is_in_spawn_zone(px, py, margin=0.2):
            continue

        r_extents = rng.uniform(0.08, 0.25, size=3)
        r_extents[2] *= 0.6
        chunk = trimesh.creation.box(extents=r_extents)
        chunk.apply_transform(trimesh.transformations.random_rotation_matrix())
        chunk.apply_translation([px, py, 0.3 * r_extents[2]])
        meshes.append(chunk)

    origin = np.array([cx, cy, 0.0])
    return meshes, origin