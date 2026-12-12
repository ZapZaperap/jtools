import numpy as np

class MyFunctionClass:
    derivative = None
    integral = None
    def __init__(self, key=None):
        self.key = key

class MyKwargsFunctionClass(MyFunctionClass):
    func = None
    def __call__(self, x, kwargs):
        c_kwargs = kwargs.get(self.key, kwargs)
        return self.__class__.func(x, c_kwargs)
        #return self.func(x, c_kwargs)

################################################################################

def dhann_unit(t, α=1 / 2):
    """
    Derivative of `hann_unit`
    """
    α1 = 1 - α
    condlist = np.abs(t) < 1 / 2
    if isinstance(t, (np.ndarray, list)):
        t = np.array(t)
        out = np.zeros_like(t)
        # out[condlist] = α*(1-np.cos(2*np.pi*t[condlist]))+np.cos(2*np.pi*t[condlist])
        out[condlist] = -2 * np.pi * α1 * np.sin(2 * np.pi * t[condlist])
        return out
    elif isinstance(t, (int, float, complex)):
        # Deprecated:
        return np.piecewise(
            t,
            condlist=condlist,
            funclist=[lambda x: -2 * np.pi * α1 * np.sin(2 * np.pi * x), lambda x: 0],
        )

################################################################################

def hann_unit(t, α=1 / 2):
    """
    Hann window c.f. https://en.wikipedia.org/wiki/Window_function#Hann_and_Hamming_windows
    :param t: time
    :type t: np.ndarray, int, float, complex
    :param α: Hann parameter, α=1/2 corresponds to the standard Hann window
    :type α: float
    :return: value of Hann window
    :rtype: np.ndarray, float
    """
    α1 = 1 - α
    condlist = np.abs(t) < 1 / 2
    if isinstance(t, (np.ndarray, list)):
        t = np.array(t)
        out = np.zeros_like(t)
        # out[condlist] = α*(1-np.cos(2*np.pi*t[condlist]))+np.cos(2*np.pi*t[condlist])
        out[condlist] = α + α1 * np.cos(2 * np.pi * t[condlist])
        return out
    elif isinstance(t, (int, float, complex)):
        # Deprecated:
        return np.piecewise(
            t,
            condlist=condlist,
            funclist=[lambda x: α + α1 * np.cos(2 * np.pi * x), lambda x: 0],
        )[()]

################################################################################
# MyKwargsFunctionClass
################################################################################

def dhann_shape(t, kwargs):
    """
    Derivative of `hann_shape`
    """
    A = kwargs["A"]
    t_shift = kwargs.get("t_shift", 0)
    return dhann_unit((t + t_shift) / (2 * A), α=1 / 2) / (2 * A)


################################################################################

def hann_shape(t, kwargs):
    """
    Hann shape with Area `kwargs["A"]` and maximum of 1
    :param t: time
    :type t: np.ndarray, int, float, complex
    :param kwargs: key word arguments
    :type kwargs: dict
    :return: Hann shape
    :rtype: np.ndarray, float
    """
    A = kwargs["A"]
    t_shift = kwargs.get("t_shift", 0)
    return hann_unit((t + t_shift) / (2 * A), α=1 / 2)

################################################################################

def hann_int(t, kwargs):
    """
    Integral of `hann_shape` from -infinity to t
    :param t: time
    :type t: float
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: integral
    :rtype: float
    """
    A = kwargs["A"]
    t_shift = kwargs.get("t_shift", 0)
    condlist = [t + t_shift <= -A, (-A < t + t_shift) & (t + t_shift <= A)]
    funclist = [
        lambda x: 0,
        lambda x: 1 / 4 * (1 + x / A) + np.sin(np.pi * x / A) / (4 * np.pi),
        lambda x: 1 / 2,
    ]
    return 2 * A * np.piecewise(t + t_shift, condlist, funclist)

def hann_int_int(t, kwargs):
    A = kwargs["A"]
    t_shift = kwargs.get("t_shift", 0)
    condlist = [t + t_shift <= -A, (-A < t + t_shift) & (t + t_shift <= A)]
    funclist = [
        lambda x: 0,
        lambda x: 1/4 * ((A+x)**2 - 2*A**2 * (1 + np.cos(np.pi*x/A))/np.pi**2),
        lambda x: A**2 + A*(x-A)
    ]
    return np.piecewise(t + t_shift, condlist, funclist)

################################################################################

def hann_ramp(t, kwargs):
    l1, l2, t1, t2 = kwargs["l1"], kwargs["l2"], kwargs["t1"], kwargs["t2"]

    return (
        hann_int(t, kwargs={"A": (t2 - t1) / 2, "t_shift": -(t2 - t1) / 2 - t1})
        * 2
        * (l2 - l1)
        / (t2 - t1)
        + l1
    )

def hann_ramp_int(t, kwargs):
    l1, l2, t1, t2 = kwargs["l1"], kwargs["l2"], kwargs["t1"], kwargs["t2"]
    return hann_int_int(t, kwargs={"A": (t2 - t1) / 2, "t_shift": -(t2 - t1) / 2 - t1})* 2 * (l2 - l1) / (t2 - t1) + l1

################################################################################

def const_func(t, kwargs):
    if isinstance(t, (int, float, complex)):
        return kwargs["value"]
    elif isinstance(t, np.ndarray):
        return np.ones_like(t) * kwargs["value"]

################################################################################

def dconst_func(t, kwargs):
    if isinstance(t, (int, float, complex)):
        return 0
    elif isinstance(t, np.ndarray):
        return np.zeros_like(t)

################################################################################

def my_switching_func(t, kwargs):
    level_values = kwargs["level_values"]
    level_durations = kwargs["level_durations"]
    transient_duration = kwargs["transient_duration"]
    t0 = kwargs["t0"]
    l_init = kwargs["l_init"]
    l_final = kwargs["l_final"]

    level_values_0 = np.array([l_init] + list(level_values) + [l_final])

    switching_times = np.zeros(2 * level_values.size + 2)
    switching_times[2::2] = level_durations
    switching_times[1::2] = transient_duration
    cummulative_times = np.cumsum(switching_times) + t0

    level_pairs_0 = np.zeros(level_values_0.size * 2)
    level_pairs_0[::2] = level_values_0.copy()
    level_pairs_0[1::2] = level_values_0.copy()
    level_pairs_0 = list(zip(level_pairs_0[:-1], level_pairs_0[1:]))

    if isinstance(t, (int, float, complex)):
        if t <= cummulative_times[0]:
            return l_init
        elif cummulative_times[-1] <= t:
            return l_final
        else:
            for t1, t2, (l1, l2) in zip(
                cummulative_times[:-1], cummulative_times[1:], level_pairs_0[1:-1]
            ):
                if (t1 < t) & (t <= t2):
                    return hann_ramp(t, {"l1": l1, "l2": l2, "t1": t1, "t2": t2})
        return ValueError

    elif isinstance(t, np.ndarray):
        out = np.zeros_like(t)
        out[t <= cummulative_times[0]] = l_init
        out[cummulative_times[-1] < t] = l_final
        for t1, t2, (l1, l2) in zip(
            cummulative_times[:-1], cummulative_times[1:], level_pairs_0[1:-1]
        ):
            cond = (t1 < t) & (t <= t2)
            # print(t1, t2, (l1,l2))
            out[cond] = hann_ramp(t[cond], {"l1": l1, "l2": l2, "t1": t1, "t2": t2})
        return out
    else:
        raise TypeError

################################################################################

def my_switching_func_int(t, kwargs):
    level_values = kwargs["level_values"]
    level_durations = kwargs["level_durations"]
    transient_duration = kwargs["transient_duration"]
    t0 = kwargs["t0"]
    l_init = kwargs["l_init"]
    l_final = kwargs["l_final"]

    level_values_0 = np.array([l_init] + list(level_values) + [l_final])

    switching_times = np.zeros(2 * level_values.size + 2)
    switching_times[2::2] = level_durations
    switching_times[1::2] = transient_duration
    cummulative_times = np.cumsum(switching_times) + t0

    level_pairs_0 = np.zeros(level_values_0.size * 2)
    level_pairs_0[::2] = level_values_0.copy()
    level_pairs_0[1::2] = level_values_0.copy()
    level_pairs_0 = list(zip(level_pairs_0[:-1], level_pairs_0[1:]))

    if isinstance(t, (int, float, complex)):
        separate_integral_values = [0]
        for t1, t2, (l1, l2) in zip(
                cummulative_times[:-1], cummulative_times[1:],
                level_pairs_0[1:-1]
        ):
            new_integral = hann_ramp_int(t2,
                                                     {"l1": 0, "l2": l2 - l1,
                                                      "t1": t1, "t2": t2}) + (
                                       t2 - t1) * l1
            separate_integral_values.append(new_integral)
            c_sum = sum(separate_integral_values[:-1])
            if (t1 < t) & (t <= t2):
                return hann_ramp_int(t, {"l1": 0, "l2": l2 - l1,
                                                     "t1": t1, "t2": t2}) + (
                                   t - t1) * l1 \
                       + c_sum
        if t < cummulative_times[0]:
            return 0
        elif cummulative_times[-1] <= t:
            return sum(separate_integral_values)

    elif isinstance(t, np.ndarray):
        out = np.zeros_like(t)
        separate_integral_values = [0]

        for t1, t2, (l1, l2) in zip(
                cummulative_times[:-1], cummulative_times[1:],
                level_pairs_0[1:-1]
        ):
            cond = (t1 < t) & (t <= t2)
            # print(t1, t2, (l1,l2))

            new_integral = hann_ramp_int(t2,
                                                     {"l1": 0, "l2": l2 - l1,
                                                      "t1": t1, "t2": t2}) + (
                                       t2 - t1) * l1
            separate_integral_values.append(new_integral)

            c_sum = sum(separate_integral_values[:-1])
            # print(c_sum)
            out[cond] = hann_ramp_int(t[cond],
                                                  {"l1": 0, "l2": l2 - l1,
                                                   "t1": t1, "t2": t2}) + (
                                    t[cond] - t1) * l1 \
                        + c_sum

        out[t <= cummulative_times[0]] = l_init
        out[cummulative_times[-1] < t] = sum(separate_integral_values)
        return out
    else:
        raise TypeError

################################################################################

def dbox_shape(t, kwargs):
    """
    Derivative of `box_shape`
    :param t: time
    :type t: np.ndarray, float, int, complex
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: box shape
    :rtype: np.ndarray, float
    """
    t_shift = kwargs.get("t_shift", 0)
    out = np.zeros_like(t + t_shift)
    out[t + t_shift == -kwargs["A"] / 2] = np.inf
    out[t + t_shift == kwargs["A"] / 2] = -np.inf
    return out

################################################################################

def box_shape(t, kwargs):
    """
    Box shape of area kwargs["A"]
    :param t: time
    :type t: np.ndarray, float, int, complex
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: box shape
    :rtype: np.ndarray, float
    """
    A = kwargs["A"]
    t_shift = kwargs.get("t_shift", 0)
    return np.heaviside((t + t_shift) + A / 2, 1) * np.heaviside(
        -((t + t_shift) - A / 2), 1
    )

################################################################################

def box_int(t, kwargs):
    """
    Integral of `box_shape` from -infinity to t
    :param t: time
    :type t: float
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: integral of `box_shape`
    :rtype: float
    """
    A = kwargs["A"]
    t_shift = kwargs.get("t_shift", 0)
    condlist = [
        (t + t_shift) / A <= -1 / 2,
        (-1 / 2 < (t + t_shift) / A) & ((t + t_shift) / A <= 1 / 2),
    ]
    funclist = [lambda x: 0, lambda x: A / 2 + x, lambda t: A]
    return np.piecewise(t + t_shift, condlist, funclist)

################################################################################

class DHannUnit(MyFunctionClass):
    def __call__(self, t, α=1 / 2):
        return dhann_unit(t, α=α)

class HannUnit(MyFunctionClass):
    def __call__(self, t, α=1 / 2):
        return hann_unit(t, α=α)

class DHannShape(MyKwargsFunctionClass):
    func = dhann_shape

class HannShape(MyKwargsFunctionClass):
    func = hann_shape

class HannInt(MyKwargsFunctionClass):
    func = hann_int

class HannIntInt(MyKwargsFunctionClass):
    func = hann_int_int

class HannRamp(MyKwargsFunctionClass):
    func = hann_ramp

class HannRampInt(MyKwargsFunctionClass):
    func = hann_ramp_int

class ConstFunc(MyKwargsFunctionClass):
    func = const_func

class DConstFunc(MyKwargsFunctionClass):
    func = dconst_func

ConstFunc.derivative = DConstFunc()

class MySwitchingFunc(MyKwargsFunctionClass):
    func = my_switching_func

class MySwitchingFuncInt(MyKwargsFunctionClass):
    func = my_switching_func_int

class DBoxShape(MyKwargsFunctionClass):
    func = dbox_shape

class BoxShape(MyKwargsFunctionClass):
    func = box_shape

class BoxInt(MyKwargsFunctionClass):
    func = box_int

const_func.integral = const_func
dconst_func.derivative = None

const_func.integral = None
const_func.derivative = dconst_func

# Hann unit (Area = 1)
dhann_unit.integral = hann_unit
dhann_unit.derivative = None

# Hann shape (Area = A)
dhann_shape.integral = hann_shape
dhann_shape.derivative = None

hann_shape.integral = hann_int
hann_shape.derivative = dhann_shape

hann_int.integral = None
hann_int.derivative = hann_shape

# Box shape
dbox_shape.integral = box_shape
dbox_shape.derivative = None

box_shape.integral = box_int
box_shape.derivative = dbox_shape

box_int.integral = None
box_int.derivative = box_int
