from .Detection import VSensor, VDetector
import numpy as np
from numba import njit


# We define the conditional functions to return both a boolearn describing whether
# a given point is inside or outside a surface boundary (or an array therof,) as well
# as an integer code describing the surface type. The key for the latter is below
# -1 : vertical planes (e.g. the floor and ceiling)
# -2 : cylindrically symmetrical walls (e.g. the cell walls)
# -3 : liquid/vapor boundary
# All non-negative integers are reserved for sensors, with the sensor index (beginning
# from 0) corresponding to the integer code

def _resolve_top_sensor_height(fill_height, sensor_height_above_fill, legacy_bottom_face_z):
    """
    Resolve the z of the bottom face of the top sensor plane.

    Parameters
    ----------
    fill_height : float
        z of the liquid surface in cm.
    sensor_height_above_fill : float or None
        Requested distance from the liquid surface to the bottom face of the
        top sensor plane in cm. If None, the legacy absolute sensor height is
        kept (backward compatible).
    legacy_bottom_face_z : float
        z of the bottom face of the top sensor plane used when
        sensor_height_above_fill is None.

    Returns
    -------
    bottom_face_z : float
        z of the bottom face of the top sensor plane in cm.
    gap : float
        sensor_height_above_fill, i.e. the distance from the liquid surface to
        the bottom face of the top sensor plane in cm.
    """
    if sensor_height_above_fill is None:
        return legacy_bottom_face_z, legacy_bottom_face_z - fill_height
    if not sensor_height_above_fill > 0:
        raise ValueError(
            f"sensor_height_above_fill must be > 0, got {sensor_height_above_fill}")
    gap = float(sensor_height_above_fill)
    return fill_height + gap, gap


def HeRALD_v1_monolithic(fill_height = 4.8, sensor_height_above_fill = None):
    sqcm_thickness = .1 #cm

    #cm; height of bottom of sensors. If sensor_height_above_fill is given, the
    # sensors (and the ceiling they are mounted on) are placed relative to the
    # liquid surface; otherwise the legacy absolute height is kept
    bottom_face_z, gap = _resolve_top_sensor_height(fill_height, sensor_height_above_fill, 5.2)
    sqcm_height = bottom_face_z

    cell_rad = 3.5 #cm
    cell_rad_sq = cell_rad*cell_rad

    @njit
    def sensor(x,y,z):
        return (z < sqcm_height ) | (x*x + y*y > cell_rad * cell_rad)

    def sensor_condition(x,y,z):
        return sensor(x,y,z), 0

    sensors = [VSensor(sensor_condition)]

    #True above the bottom; false below
    @njit
    def bottom(x,y,z):
        return (z > 0)
    def bottom_conditions(x, y, z):
        return bottom(x,y,z), -1

    #True below the top; false above
    @njit
    def top(x,y,z):
        return (z < sqcm_height + .5*sqcm_thickness)
    def top_conditions(x,y,z):
        return top(x,y,z), -1

    #True inside the walls; false outside the walls
    @njit
    def wall(x,y,z):
        return (x*x + y*y < cell_rad_sq)
    def wall_conditions(x, y, z):
        return wall(x,y,z), -2

    #True below the liquid level; false above
    @njit
    def liquid(x,y,z):
        return (z < fill_height)
    def liquid_surface(x, y, z):
        return liquid(x,y,z), -3

    #True inside the liquid volume; false outside
    @njit
    def liquid_conditions(x, y, z):
        return ((x*x + y*y < cell_rad_sq) & (z < fill_height) & (z > 0))

    detector = VDetector(top_conditions,
                       bottom_conditions,
                       wall_conditions,
                       liquid_surface,
                       liquid_conditions,
                       sensors = sensors,
                       QP_wall_reflection_prob=.3,
                       QP_wall_diffuse_prob=1.0,
                       QP_wall_Andreev_prob=0.0,
                       QP_sensor_reflection_prob = 0,
                       QP_sensor_diffuse_prob = 0,
                       QP_sensor_Andreev_prob=0.0)

    # Geometry metadata (used by the plotting/analysis notebooks)
    detector.name = 'HeRALD_v1_monolithic'
    detector.cell_radius = cell_rad
    detector.fill_height = fill_height
    detector.sensor_height_above_fill = gap
    detector.ceiling_height = sqcm_height + .5*sqcm_thickness
    detector.sensor_geometry = [
        dict(id=0, location='top', shape='disk', side=None,
             x=0.0, y=0.0, half_width=None, radius=cell_rad,
             z_min=sqcm_height, z_max=sqcm_height + sqcm_thickness,
             thickness=sqcm_thickness),
    ]

    return detector

def HeRALD_v1(fill_height = 4.8, sensor_height_above_fill = None):
    sqcm_thickness = .1 #cm
    sqcm_width = 1 #cm
    sqcm_pitch = 1.1 #cm

    #cm; height of bottom of sensors. If sensor_height_above_fill is given, the
    # sensors (and the ceiling they are mounted on) are placed relative to the
    # liquid surface; otherwise the legacy absolute height is kept
    bottom_face_z, gap = _resolve_top_sensor_height(fill_height, sensor_height_above_fill, 5.2)
    sqcm_height = bottom_face_z

    cell_rad = 3.5 #cm
    cell_rad_sq = cell_rad*cell_rad


    array_map = np.array([[0,0,1,1,0,0],
                         [0,1,1,1,1,0],
                         [1,1,1,1,1,1],
                         [1,1,1,1,1,1],
                         [0,1,1,1,1,0],
                         [0,0,1,1,0,0]])


    @njit #True outside the detector; false inside
    def prelim(x,y,z,x0,y0,z0):
        return (np.abs(x-x0) > sqcm_width/2) | (np.abs(y-y0) > sqcm_width/2) | (z < z0 - sqcm_thickness/2)
    # @njit
    # def prelim(x, y, z, x0, y0, z0):
    #     w = .5
    #     t = .05
    #     n = x.size
    #     out = np.empty(n, dtype=np.bool_)
    #     for i in range(n):
    #         out[i] = (x[i]-x0 > w or x[i]-x0 < -w or
    #                 y[i]-y0 > w or y[i]-y0 < -w or
    #                 z[i] < z0 - t)
    #     return out

    def sensor_condition(x,y,z,x0,y0,z0, index):
        return prelim(x,y,z,x0,y0,z0), index

    def create_sensors_condition(x0,y0,z0, name):
        return lambda x,y,z: sensor_condition(x,y,z, x0, y0, z0, name)

    sensor_conditions = []
    sensor_locations = {}
    top_xy = []
    sensor_id = 0
    for i in range(array_map.shape[0]):
        for j in range(array_map.shape[1]):
            if array_map[i,j] > .5:
                x0, y0 = (i - 2.5)*sqcm_pitch, (j - 2.5)*sqcm_pitch,
                # print(x0,y0)
                sensor_conditions.append(create_sensors_condition(x0,y0, sqcm_height+ .5*sqcm_thickness, int(sensor_id)))
                sensor_locations[str(sensor_id)] = (x0,y0)
                top_xy.append((x0, y0))
                sensor_id += 1

                # continue

    sensors = []
    for condition in sensor_conditions:
        sensors.append(VSensor(condition))

    #True above the bottom; false below
    @njit
    def bottom(x,y,z):
        return (z > 0)
    def bottom_conditions(x, y, z):
        return bottom(x,y,z), -1

    #True below the top; false above
    @njit
    def top(x,y,z):
        return (z < sqcm_height + .5*sqcm_thickness)
    def top_conditions(x,y,z):
        return top(x,y,z), -1

    #True inside the walls; false outside the walls
    @njit
    def wall(x,y,z):
        return (x*x + y*y < cell_rad_sq)
    def wall_conditions(x, y, z):
        return wall(x,y,z), -2

    #True below the liquid level; false above
    @njit
    def liquid(x,y,z):
        return (z < fill_height)
    def liquid_surface(x, y, z):
        return liquid(x,y,z), -3

    #True inside the liquid volume; false outside
    @njit
    def liquid_conditions(x, y, z):
        return ((x*x + y*y < cell_rad_sq) & (z < fill_height) & (z > 0))

    detector = VDetector(top_conditions,
                       bottom_conditions,
                       wall_conditions,
                       liquid_surface,
                       liquid_conditions,
                       sensors = sensors,
                       QP_wall_reflection_prob=.3,
                       QP_wall_diffuse_prob=1.0,
                       QP_wall_Andreev_prob=0.0,
                       QP_sensor_reflection_prob = 0,
                       QP_sensor_diffuse_prob = 0,
                       QP_sensor_Andreev_prob=0.0)

    # Geometry metadata (used by the plotting/analysis notebooks)
    detector.name = 'HeRALD_v1'
    detector.cell_radius = cell_rad
    detector.fill_height = fill_height
    detector.sensor_height_above_fill = gap
    detector.ceiling_height = sqcm_height + .5*sqcm_thickness
    detector.sensor_geometry = [
        dict(id=n, location='top', shape='square', side=None,
             x=x0, y=y0, half_width=sqcm_width/2, radius=None,
             z_min=sqcm_height, z_max=sqcm_height + sqcm_thickness,
             thickness=sqcm_thickness)
        for n, (x0, y0) in enumerate(top_xy)
    ]

    return detector

def HeRALD_LBNL(fill_height=3, sensor_height_above_fill=None):

    cell_rad = 2.381 # cm
    cell_rad_sq = cell_rad*cell_rad
    sensor_XY_pitch = 1.14
    sensor_thickness = .1 # cm
    sensor_width = 1

    # z of the center of the top sensors; also the ceiling plane. If
    # sensor_height_above_fill is given, the top sensors (and the ceiling they
    # are mounted on) are placed relative to the liquid surface; otherwise the
    # legacy absolute height is kept
    bottom_face_z, gap = _resolve_top_sensor_height(fill_height, sensor_height_above_fill, 3.68)
    sensor_Z_pitch = bottom_face_z + sensor_thickness/2

    @njit
    def sensor_top(x,y,z,x0,y0,z0):
        return (np.abs(x-x0) > sensor_width/2) | (np.abs(y-y0) > sensor_width/2) | (z < z0 - sensor_thickness/2)
    @njit
    def sensor_bot(x,y,z,x0,y0,z0):
        return (np.abs(x-x0) > sensor_width/2) | (np.abs(y-y0) > sensor_width/2) | (z > z0 + sensor_thickness/2)

    def sensor_condition_top(x,y,z,x0,y0,z0, index):
        return sensor_top(x,y,z,x0,y0,z0), index

    def sensor_condition_bot(x,y,z,x0,y0,z0, index):
        return sensor_bot(x,y,z,x0,y0,z0), index

    def create_sensors_condition_top(x0,y0,z0, index):
        return lambda x,y,z: sensor_condition_top(x,y,z, x0, y0, z0, index)

    def create_sensors_condition_bot(x0,y0,z0, index):
        return lambda x,y,z: sensor_condition_bot(x,y,z, x0, y0, z0, index)

    array_map = np.array([[1,1],
                          [1,1]])

    sensor_conditions = []
    sensor_locations = {}
    top_xy = []
    bot_xy = []
    sensor_id = 0

    for i in range(array_map.shape[0]):
        for j in range(array_map.shape[1]):
            if array_map[i,j] > .5:
                x0, y0 = (i - .5)*sensor_XY_pitch, (j - .5)*sensor_XY_pitch,
                # print(x0,y0)
                sensor_conditions.append(create_sensors_condition_top(x0,y0, sensor_Z_pitch, int(sensor_id)))
                sensor_locations[str(sensor_id)] = (x0,y0)
                top_xy.append((x0, y0))
                sensor_id += 1

    for i in range(array_map.shape[0]):
        for j in range(array_map.shape[1]):
            if array_map[i,j] > .5:
                x0, y0 = (i - .5)*sensor_XY_pitch, (j - .5)*sensor_XY_pitch,
                # print(x0,y0)
                sensor_conditions.append(create_sensors_condition_bot(x0,y0, 0, int(sensor_id)))
                sensor_locations[str(sensor_id)] = (x0,y0)
                bot_xy.append((x0, y0))
                sensor_id += 1
    locations = ['top', 'top', 'top', 'top', 'bottom', 'bottom', 'bottom', 'bottom']
    sensors = []
    i=0
    for condition in sensor_conditions:
        sensors.append(VSensor(condition, location = locations[i]))
        i+=1

    @njit
    def bottom(x,y,z):
        return (z > 0)

    def bottom_conditions(x, y, z):
        return bottom(x,y,z), -1

    @njit
    def top(x,y,z):
        return (z < sensor_Z_pitch)

    def top_conditions(x,y,z):
        return top(x,y,z), -1

    @njit
    def wall(x,y,z):
        return (x*x + y*y < cell_rad_sq)

    def wall_conditions(x, y, z):
        return wall(x,y,z), -2

    @njit
    def liquid(x,y,z):
        return (z < fill_height)

    def liquid_surface(x, y, z):
        return liquid(x,y,z), -3

    @njit
    def liquid_conditions(x, y, z):
        return ((x*x + y*y < cell_rad_sq) & (z < fill_height) & (z > 0))

    detector = VDetector(top_conditions,
                     bottom_conditions,
                     wall_conditions,
                     liquid_surface,
                     liquid_conditions,
                     sensors = sensors,
                     QP_wall_reflection_prob=.3,
                     QP_wall_diffuse_prob=1.0,
                     QP_wall_Andreev_prob=0.0,
                     QP_sensor_reflection_prob = 0,
                     QP_sensor_diffuse_prob = 0,
                     QP_sensor_Andreev_prob=0.0,
                     UV_wall_reflection_prob = .3,
                     UV_wall_diffuse_prob = 1.0)

    # Geometry metadata (used by the plotting/analysis notebooks)
    detector.name = 'HeRALD_LBNL'
    detector.cell_radius = cell_rad
    detector.fill_height = fill_height
    detector.sensor_height_above_fill = gap
    detector.ceiling_height = sensor_Z_pitch
    detector.sensor_geometry = (
        [dict(id=n, location='top', shape='square', side=None,
              x=x, y=y, half_width=sensor_width/2, radius=None,
              z_min=sensor_Z_pitch - sensor_thickness/2,
              z_max=sensor_Z_pitch + sensor_thickness/2,
              thickness=sensor_thickness)
         for n, (x, y) in enumerate(top_xy)]
        + [dict(id=n, location='bottom', shape='square', side=None,
                x=x, y=y, half_width=sensor_width/2, radius=None,
                z_min=-sensor_thickness/2, z_max=sensor_thickness/2,
                thickness=sensor_thickness)
           for n, (x, y) in enumerate(bot_xy, start=len(top_xy))]
    )

    return detector


def HeRALD_LBNL_TopOnly(fill_height=3, sensor_height_above_fill=None):

    cell_rad = 2.381 # cm
    cell_rad_sq = cell_rad*cell_rad
    sensor_XY_pitch = 1.14
    sensor_thickness = .1 # cm
    sensor_width = 1

    # z of the center of the top sensors; also the ceiling plane. If
    # sensor_height_above_fill is given, the top sensors (and the ceiling they
    # are mounted on) are placed relative to the liquid surface; otherwise the
    # legacy absolute height is kept
    bottom_face_z, gap = _resolve_top_sensor_height(fill_height, sensor_height_above_fill, 3.68)
    sensor_Z_pitch = bottom_face_z + sensor_thickness/2

    @njit
    def sensor_top(x,y,z,x0,y0,z0):
        return (np.abs(x-x0) > sensor_width/2) | (np.abs(y-y0) > sensor_width/2) | (z < z0 - sensor_thickness/2)

    def sensor_condition_top(x,y,z,x0,y0,z0, index):
        return sensor_top(x,y,z,x0,y0,z0), index

    def create_sensors_condition_top(x0,y0,z0, index):
        return lambda x,y,z: sensor_condition_top(x,y,z, x0, y0, z0, index)

    array_map = np.array([[1,1],
                          [1,1]])

    sensor_conditions = []
    sensor_locations = {}
    top_xy = []
    sensor_id = 0

    for i in range(array_map.shape[0]):
        for j in range(array_map.shape[1]):
            if array_map[i,j] > .5:
                x0, y0 = (i - .5)*sensor_XY_pitch, (j - .5)*sensor_XY_pitch,
                sensor_conditions.append(create_sensors_condition_top(x0,y0, sensor_Z_pitch, int(sensor_id)))
                sensor_locations[str(sensor_id)] = (x0,y0)
                top_xy.append((x0, y0))
                sensor_id += 1

    sensors = []
    for condition in sensor_conditions:
        sensors.append(VSensor(condition, location='top'))

    @njit
    def bottom(x,y,z):
        return (z > 0)

    def bottom_conditions(x, y, z):
        return bottom(x,y,z), -1

    @njit
    def top(x,y,z):
        return (z < sensor_Z_pitch)

    def top_conditions(x,y,z):
        return top(x,y,z), -1

    @njit
    def wall(x,y,z):
        return (x*x + y*y < cell_rad_sq)

    def wall_conditions(x, y, z):
        return wall(x,y,z), -2

    @njit
    def liquid(x,y,z):
        return (z < fill_height)

    def liquid_surface(x, y, z):
        return liquid(x,y,z), -3

    @njit
    def liquid_conditions(x, y, z):
        return ((x*x + y*y < cell_rad_sq) & (z < fill_height) & (z > 0))

    detector = VDetector(top_conditions,
                     bottom_conditions,
                     wall_conditions,
                     liquid_surface,
                     liquid_conditions,
                     sensors = sensors,
                     QP_wall_reflection_prob=.3,
                     QP_wall_diffuse_prob=1.0,
                     QP_wall_Andreev_prob=0.0,
                     QP_sensor_reflection_prob = 0,
                     QP_sensor_diffuse_prob = 0,
                     QP_sensor_Andreev_prob=0.0,
                     UV_wall_reflection_prob = .3,
                     UV_wall_diffuse_prob = 1.0)

    # Geometry metadata (used by the plotting/analysis notebooks)
    detector.name = 'HeRALD_LBNL_TopOnly'
    detector.cell_radius = cell_rad
    detector.fill_height = fill_height
    detector.sensor_height_above_fill = gap
    detector.ceiling_height = sensor_Z_pitch
    detector.sensor_geometry = [
        dict(id=n, location='top', shape='square', side=None,
             x=x, y=y, half_width=sensor_width/2, radius=None,
             z_min=sensor_Z_pitch - sensor_thickness/2,
             z_max=sensor_Z_pitch + sensor_thickness/2,
             thickness=sensor_thickness)
        for n, (x, y) in enumerate(top_xy)
    ]

    return detector


def HeRALD_UMass_splitCPD(fill_height = 2.7, sensor_height_above_fill = None):
    cell_rad = 3.5 #cm

    # height of bottom of the CPDs. If sensor_height_above_fill is given, the
    # CPDs (and the ceiling above them) are placed relative to the liquid
    # surface; otherwise the legacy absolute height is kept
    bottom_face_z, gap = _resolve_top_sensor_height(fill_height, sensor_height_above_fill, 3.0)
    CPD_height = bottom_face_z

    CPD_rad = 3.5

    @njit
    def sensor0(x,y,z):
        return (z < CPD_height) | (x < .05) | (x*x+y*y > CPD_rad*CPD_rad)
    def sensor0_conditions(x, y, z):
        return sensor0(x,y,z), 0

    @njit
    def sensor1(x,y,z):
        return (z < CPD_height) | (x > -.05) | (x*x+y*y > CPD_rad*CPD_rad)
    def sensor1_conditions(x, y, z):
        return sensor1(x,y,z), 1

    @njit
    def bottom(x,y,z):
        return (z > 0)
    def bottom_conditions(x, y, z):
        return bottom(x,y,z), -1

    @njit
    def top(x,y,z):
        return (z < CPD_height + 1)
    def top_conditions(x,y,z):
        return top(x,y,z), -1

    @njit
    def wall(x,y,z):
        return (x*x + y*y < cell_rad*cell_rad)
    def wall_conditions(x, y, z):
        return wall(x,y,z), -2

    @njit
    def liquid(x,y,z):
       return (z < fill_height)
    def liquid_surface(x, y, z):
        return liquid(x,y,z), -3

    @njit
    def liquid_conditions(x, y, z):
        return ((x*x + y*y < cell_rad*cell_rad) & (z < fill_height) & (z > 0))

    sensors = []
    locations = ['top', 'top']
    sensor_conditions = [sensor0_conditions,sensor1_conditions]
    i=0
    for condition in sensor_conditions:
        sensors.append(VSensor(condition, location = locations[i]))
        i+=1


    detector = VDetector(top_conditions,
                     bottom_conditions,
                     wall_conditions,
                     liquid_surface,
                     liquid_conditions,
                     sensors = sensors,
                     QP_wall_reflection_prob=.3,
                     QP_wall_diffuse_prob=1.0,
                     QP_wall_Andreev_prob=0.0,
                     QP_sensor_reflection_prob = 0,
                     QP_sensor_diffuse_prob = 0,
                     QP_sensor_Andreev_prob=0.0,
                     UV_wall_reflection_prob = .3,
                     UV_wall_diffuse_prob = 1.0)

    # Geometry metadata (used by the plotting/analysis notebooks). The two
    # half-disks leave a 0.1 cm dead strip (|x| < 0.05) between them.
    detector.name = 'HeRALD_UMass_splitCPD'
    detector.cell_radius = cell_rad
    detector.fill_height = fill_height
    detector.sensor_height_above_fill = gap
    detector.ceiling_height = CPD_height + 1
    detector.sensor_geometry = [
        dict(id=0, location='top', shape='half_disk', side='+x',
             x=0.0, y=0.0, half_width=None, radius=CPD_rad,
             z_min=CPD_height, z_max=CPD_height, thickness=0.0),
        dict(id=1, location='top', shape='half_disk', side='-x',
             x=0.0, y=0.0, half_width=None, radius=CPD_rad,
             z_min=CPD_height, z_max=CPD_height, thickness=0.0),
    ]

    return detector


def HeRALD_UMass_monolithic(fill_height = 2.77, sensor_height_above_fill = None):
    cell_rad = 3.5 #cm

    # height of bottom of the CPD. If sensor_height_above_fill is given, the
    # CPD (and the ceiling above it) are placed relative to the liquid
    # surface; otherwise the legacy absolute height is kept
    bottom_face_z, gap = _resolve_top_sensor_height(fill_height, sensor_height_above_fill, 3.0)
    CPD_height = bottom_face_z

    CPD_rad = 3.5

    @njit
    def sensor0(x,y,z):
        return (z < CPD_height) | (x*x+y*y > CPD_rad*CPD_rad)
    def sensor0_conditions(x, y, z):
        return sensor0(x,y,z), 0


    @njit
    def bottom(x,y,z):
        return (z > 0)
    def bottom_conditions(x, y, z):
        return bottom(x,y,z), -1

    @njit
    def top(x,y,z):
        return (z < CPD_height + 1)
    def top_conditions(x,y,z):
        return top(x,y,z), -1

    @njit
    def wall(x,y,z):
        return (x*x + y*y < cell_rad*cell_rad)
    def wall_conditions(x, y, z):
        return wall(x,y,z), -2

    @njit
    def liquid(x,y,z):
       return (z < fill_height)
    def liquid_surface(x, y, z):
        return liquid(x,y,z), -3

    @njit
    def liquid_conditions(x, y, z):
        return ((x*x + y*y < cell_rad*cell_rad) & (z < fill_height) & (z > 0))

    sensors = []
    locations = ['top']
    sensor_conditions = [sensor0_conditions]
    i=0
    for condition in sensor_conditions:
        sensors.append(VSensor(condition, location = locations[i]))
        i+=1


    detector = VDetector(top_conditions,
                     bottom_conditions,
                     wall_conditions,
                     liquid_surface,
                     liquid_conditions,
                     sensors = sensors,
                     QP_wall_reflection_prob=.3,
                     QP_wall_diffuse_prob=1.0,
                     QP_wall_Andreev_prob=0.0,
                     QP_sensor_reflection_prob = 0,
                     QP_sensor_diffuse_prob = 0,
                     QP_sensor_Andreev_prob=0.0,
                     UV_wall_reflection_prob = .3,
                     UV_wall_diffuse_prob = 1.0)

    # Geometry metadata (used by the plotting/analysis notebooks)
    detector.name = 'HeRALD_UMass_monolithic'
    detector.cell_radius = cell_rad
    detector.fill_height = fill_height
    detector.sensor_height_above_fill = gap
    detector.ceiling_height = CPD_height + 1
    detector.sensor_geometry = [
        dict(id=0, location='top', shape='disk', side=None,
             x=0.0, y=0.0, half_width=None, radius=CPD_rad,
             z_min=CPD_height, z_max=CPD_height, thickness=0.0),
    ]

    return detector

