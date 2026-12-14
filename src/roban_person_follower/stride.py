"""Runtime stride limits, in metres, shared by HTTP and ROS."""


def valid_stride(forward, approach):
    return (type(forward) in (int, float) and type(approach) in (int, float)
            and .005 <= approach <= forward <= .05)
