from isaaclab.terrains import TerrainGeneratorCfg

from quadruped_robot.terrains.sub_terrains_cfg import MeshEarthquakeDebrisTerrainCfg

EARTHQUAKE_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(10.0, 10.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=True,  # sinh một lần, các lần train sau load lại
    sub_terrains={"earthquake_rubble": MeshEarthquakeDebrisTerrainCfg(proportion=0.5)},
)
