import logging

logger = logging.getLogger(__name__)

import numpy as np
from jtools import shape_tools
from scipy.signal import hilbert
from scipy.interpolate import interp1d
from scipy.special import sici
from scipy.integrate import quad
import warnings

def bcf_linear(ω, kwargs):
    """
    Linearized bcf function around ω0 and at 0 temperatur. Incline at ω0 is kwargs["m"]
    :param ω: frequency
    :type ω: np.ndarray, float
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: linearized bcf
    :rtype: np.ndarray
    """
    out = kwargs["Γ0"] + kwargs.get("m",1)*(ω - kwargs["ω0"])
    return np.heaviside(out,0) * np.heaviside(ω,0)* out

def bcf_0k_constant(ω, kwargs):
    """
    Constant bcf at zero temperature
    :param ω: frequency
    :type ω: np.ndarray, float
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: bcf constant at 0k
    :rtype: np.ndarray, float
    """
    return kwargs["Γ0"] * np.heaviside(ω, 1)

def bcf_hann(ω, kwargs):
    """
    Hann shaped bcf with value Γ0 at ω0 and width ωc.
    :param ω: frequency
    :type ω: np.ndarray, float
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: hann shaped bcf
    :rtype: np.ndarray, float
    """
    Γ0 = kwargs["Γ0"]
    ωc = kwargs["ωc"]
    ω0 = kwargs["ω0"]

    out = shape_tools.hann_shape(ω - ωc, {"A": ωc})
    out *= Γ0 / shape_tools.hann_shape(ω0 - ωc, {"A": ωc})
    return out

def _bose_einstein(ω, kwargs):
    """
    Bose einstein distribution
    Note: imported from NAME project
    Not to be used directly! Use vectorized `bose_einstein_vec` and `bose_einstein`
    :param ω: frequency
    :type ω: float
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: Bose Einstein distribution
    :rtype: float
    """
    β = kwargs["β"]
    if β == np.inf:
        return -np.heaviside(-ω, 1.0)
    if ω == 0:
        return 1.0
    else:
        return 1/(np.exp(β*ω)-1)

_bose_einstein_vec = np.vectorize(_bose_einstein)

def bose_einstein(ω, kwargs):
    """
    Bose einstein distribution, vectorized
    :param ω: frequency
    :type ω: np.ndarray, int, float, complex
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: bose einstein distribution
    :rtype: np.ndarray, float
    """
    if isinstance(ω, (int, float, complex, np.int_)):
        return _bose_einstein(ω, kwargs)
    elif isinstance(ω, (list, np.ndarray)):
        return _bose_einstein_vec(ω, kwargs)
    else:
        logger.debug('Type: %s', type(ω))
        raise TypeError

def jω_ohmic(ω, kwargs):
    Γ0 = kwargs["Γ0"]
    ω0 = kwargs["ω0"]
    s = kwargs.get("s", 3)
    out = Γ0 * (ω / ω0) ** s
    return out

def bcf_real(ω, kwargs):
    """
    Real part of optical (ohmic) BCF
    :param ω: frequency
    :type ω: np.ndarray, float
    :param kwargs: keyword arguments
    :type kwargs: dict
    :return: real part of BCF
    :rtype: np.ndarray, float
    """
    Γ0 = kwargs["Γ0"]
    ω0 = kwargs["ω0"]
    ωc = kwargs["ωc"]
    out = Γ0 * (ω / ω0) **3 * np.exp(-np.abs(ω)/ωc) * (1 + bose_einstein(ω, kwargs)) / (1 + bose_einstein(ω0, kwargs))
    return out

def bcf_imag(omega, kwargs, n_points=1000, co_factor=10):
    """
    Imaginary part of optical (ohmic) BCF. Note: heavily dependent on cut-off frequency
    :param omega: frequency
    :type omega: float, np.ndarray
    :param kwargs: keyword arguments
    :type kwargs: dict
    :param n_points: number of points used for interpolation
    :type n_points: int
    :param co_factor: cut-off factor. Multiplies the cut-off frequency
    :type co_factor: float
    :return: imaginary part of BCF
    :rtype: np.ndarray, float
    """
    ωc = kwargs["ωc"]
    ω_list = np.linspace(-co_factor * ωc, co_factor * ωc, n_points)
    real = bcf_real(ω_list, kwargs)
    imag = hilbert(real)
    f = interp1d(ω_list, imag)
    out = f(omega)
    if isinstance(omega, (int, float)):
        return float(out)
    elif isinstance(omega, (list, np.ndarray)):
        return out
    else:
        raise TypeError

class MyBCFClass(shape_tools.MyFunctionClass):
    func = None

    def __init__(self, key="bcf_kwargs"):
        super(MyBCFClass, self).__init__(key=key)

    def jω(self, ω, kwargs):
        c_kwargs = kwargs.get(self.key, kwargs)
        c_kwargs = c_kwargs | kwargs
        return self.__class__.func(ω, c_kwargs)

    def jω_w_cut_off(self, ω, kwargs):
        c_kwargs = kwargs.get(self.key, kwargs)
        if "cut_off" not in c_kwargs:
            raise ValueError
        if c_kwargs["cut_off"] == "exponential":
            co = np.exp(-np.abs(ω)/c_kwargs["ωc"])
        elif c_kwargs["cut_off"] == "hard":
            co = np.heaviside(c_kwargs["ωc"] - np.abs(ω), 1)
        elif c_kwargs["cut_off"] == "gaussian":
            co = np.exp(-ω**2 / c_kwargs["ωc"]**2)
        else:
            raise NotImplementedError

        out = self.jω(ω, kwargs) * co
        return out

    def decay_rates(self, ω, kwargs):
        c_kwargs = kwargs.get(self.key, kwargs)
        normalize_n = c_kwargs.get("normalize_n", False)
        cut_off = c_kwargs.get("cut_off", True)

        n1 = (1 + bose_einstein(ω, c_kwargs))
        n0 = 1

        if normalize_n:
            n0 = (1 + bose_einstein(kwargs["ω0"], c_kwargs))

        if cut_off:
            out = self.jω_w_cut_off(ω, kwargs) * n1/n0
        else:
            out = self.jω(ω, kwargs) * n1/n0
        return out

    def _jω_func(self, kwargs):
        def _jω(ω):
            return self.jω(ω, kwargs)
        return _jω

    def _jω_w_cut_off_func(self, kwargs):
        def _jω_w_cut_off(ω):
            return self.jω_w_cut_off(ω, kwargs)
        return _jω_w_cut_off

    def _decay_rates_func(self, kwargs):
        def _decay_rates(ω):
            return self.decay_rates(ω, kwargs)
        return _decay_rates

class BCFOhmic(MyBCFClass):
    func = jω_ohmic

class BCFHann(MyBCFClass):
    func = bcf_hann

    def time_domain(self, t):
        c_kwargs = self.kwargs.get(self.key, self.kwargs)
        A = c_kwargs["ωc"]
        π = np.pi

        aux0 = (0. + -0.25j) * ((np.exp(((0. + -2.j) * (A * t)))) * (
                    (-1. + (np.exp(((0. + 2.j) * (A * t))))) * π))
        output = (aux0 / ((π ** 2) - ((A ** 2) * (t ** 2)))) / t
        return output

    def time_domain_abs(self, t):
        c_kwargs = self.kwargs.get(self.key, self.kwargs)
        A = c_kwargs["ωc"]
        π = np.pi

        output = ((0.5 * (π * (np.abs((np.sin((A * t))))))) / (
            np.abs(((π ** 2) - ((A ** 2) * (t ** 2)))))) / t
        return output

    def time_scales_cgme(self, T, **add_kwargs):
        if not "limit" in add_kwargs:
            add_kwargs["limit"] = 1000
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            τSB_inv, ϵSB_inv = quad(lambda t: np.abs(self.time_domain(t, self.kwargs)),
                       a=0, b=np.inf, **add_kwargs)
            τSB = 1/τSB_inv

            τB_nom, ϵB_nom = quad(lambda t: t * np.abs(self.time_domain(t, self.kwargs)), a=0,
                 b=T, limit=1000)

            τB = τB_nom * τSB

            return τSB, τB
