from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass

from .sub_terrains import mesh_earthquake_debris_terrain


@configclass
class MeshEarthquakeDebrisTerrainCfg(SubTerrainBaseCfg):
    """Cấu hình địa hình đống đổ nát và khe nứt động đất dạng Pure Trimesh 3D."""

    function = mesh_earthquake_debris_terrain

    ground_grid_size: tuple[int, int] = (3, 3)
    """Số lượng mảng nền chia lưới (nx, ny) để hình thành mạng lưới khe nứt."""

    crack_width_range: tuple[float, float] = (0.04, 0.16)
    """Độ rộng khe nứt đứt gãy (mét) tăng dần theo difficulty."""

    crack_depth_range: tuple[float, float] = (0.06, 0.25)
    """Độ sâu khe nứt đứt gãy (mét) tăng dần theo difficulty."""

    ground_heave_range: tuple[float, float] = (0.005, 0.05)
    """Biên độ sụt lún/nhấp nhô giữa các mảng nền bị nứt (mét)."""

    split_slab_prob: float = 0.35
    """Xác suất một tấm bê tông vỡ bị nứt đôi thành 2 mảnh rời."""

    num_slabs_range: tuple[int, int] = (10, 50)
    """Số lượng tấm bê tông vỡ trong mỗi ô (min -> max theo difficulty)."""

    max_tilt_deg_range: tuple[float, float] = (3.0, 25.0)
    """Góc nghiêng tối đa của các tấm sàn và dầm đổ (độ)."""

    max_height_range: tuple[float, float] = (0.02, 0.16)
    """Độ cao chồng lớp tối đa của các mảnh vỡ (mét)."""

    num_beams_range: tuple[int, int] = (5, 30)
    """Số lượng thanh dầm/cột bê tông gác chéo."""

    num_rubble_range: tuple[int, int] = (50, 100)
    """Số lượng viên gạch/đá vụn rải rác."""

    platform_width: float = 1.5
    """Kích thước vùng phẳng an toàn ở tâm để spawn robot (mét)."""