"""Shared algebraic, Alexander-polynomial, and legacy Sage import utilities."""

from fractions import Fraction
import importlib
import os
import sys
import logging
import subprocess
import shutil

from sage.all import ZZ, Integer, PolynomialRing, QQ, Rational, floor, gcd


def validated_exact_rational(value, name="value"):
    r"""Return ``QQ(value)`` for exact Python/Sage rational inputs.

    Accepts ``int``, ``fractions.Fraction``, Sage ``Integer``, and Sage
    ``Rational`` (explicitly rejecting ``bool``, ``float``, ``RR``, ``RDF``,
    ``str``, etc. so inexact numbers are never silently rationalized).
    """
    if isinstance(value, bool) or not isinstance(
        value, (int, Integer, Rational, Fraction)
    ):
        raise TypeError(f"{name} must be an exact rational number.")
    return QQ(value)


def mod_one(n):
    r"""Return the fractional part of ``n`` in the half-open interval ``[0, 1)``.

    Exact rational inputs (such as Sage ``QQ``/``ZZ``) are recommended so
    exactness is preserved; floating-point inputs near ``0`` from below are
    clamped to ``0`` rather than returning ``1.0``.

    Examples:
        ::

            sage: from gaknot.utils.utility import mod_one
            sage: mod_one(9 + 3/4)
            3/4
            sage: mod_one(-9 + 3/4)
            3/4
            sage: mod_one(-3/4)
            1/4
    """
    result = n - floor(n)
    if result >= 1:
        return result.parent()(0) if hasattr(result, "parent") else type(result)(0)
    return result


def _validate_torus_parameters(p, q):
    """Validate that ``p`` and ``q`` are coprime positive integers."""
    if (
        isinstance(p, bool)
        or isinstance(q, bool)
        or not isinstance(p, (int, Integer))
        or not isinstance(q, (int, Integer))
    ):
        raise TypeError(f"Parameters p and q must be integers. Got {type(p)}, {type(q)}.")

    p_int = Integer(p)
    q_int = Integer(q)
    if p_int < 1 or q_int < 1:
        raise ValueError(f"Parameters p and q must be >= 1. Got ({p}, {q}).")
    if gcd(p_int, q_int) != 1:
        raise ValueError(f"Parameters p and q must be relatively prime. Got gcd({p}, {q}) != 1.")
    return p_int, q_int


def alexander_polynomial_torus_knot(p, q):
    """Compute the normalized Alexander polynomial of the torus knot ``T(p,q)``.

    Returns the unique representative in ``ZZ[t]`` with ``Delta(0) = 1``,
    positive leading coefficient, and degree ``(p - 1)(q - 1)``.
    """
    p_int, q_int = _validate_torus_parameters(p, q)
    R = PolynomialRing(ZZ, 't')
    t = R.gen()
    num = (t**(p_int * q_int) - 1) * (t - 1)
    den = (t**p_int - 1) * (t**q_int - 1)
    q_poly, rem = num.quo_rem(den)
    if rem != 0:
        raise ValueError(f"Non-exact division in Alexander polynomial for ({p}, {q}).")
    return q_poly


def alexander_polynomial_iterated_knot(desc):
    """Compute the normalized Alexander polynomial for an iterated torus knot.

    Uses ``Delta_{K_(p,q)}(t) = Delta_{T(p,q)}(t) * Delta_K(t^p)`` where ``p``
    is the longitudinal winding number.  An empty ``desc`` returns ``1`` (the
    Alexander polynomial of the unknot).
    """
    R = PolynomialRing(ZZ, 't')
    t = R.gen()
    poly = R(1)

    for p, q in desc:
        p_int, q_int = _validate_torus_parameters(p, q)
        Delta_pq = alexander_polynomial_torus_knot(p_int, q_int)
        # Evaluate the companion's polynomial at t^p and multiply by the pattern's polynomial
        poly = poly(t**p_int) * Delta_pq

    return poly


def import_sage(module_name, package=None, path=''):
    r"""Import or reload a Sage module, preparsing its ``.sage`` file first.

    If ``module_name.sage`` exists, it is preparsed with ``sage --preparse``
    into ``module_name.py``, replacing any earlier copy. Otherwise an
    existing ``module_name.py`` is used. A module that is already imported
    is reloaded. Only the legacy scripts use this; the package itself is
    preparsed by ``make build``.

    Args:
        module_name: Name of the module, without a file extension.
        package: Dotted package name, when the module belongs to a package.
            Its components are appended to ``path``.
        path: Directory in which the files are looked up.

    Returns:
        The imported or reloaded module.

    Raises:
        EnvironmentError: If ``sage`` is required for preparsing and not on PATH.
        FileNotFoundError: If neither the ``.sage`` nor ``.py`` file exists.
        subprocess.CalledProcessError: If ``sage --preparse`` fails.

    Examples:
        Import ``signature.sage`` from the current directory, as
        ``import signature as sg`` would for a Python module::

            from utility import import_sage
            sg = import_sage("signature")
    """
    
    logging.info("\n\nimport_sage called with arguments:" +
                 "\n\tmodule_name: " + module_name +
                 "\n\tpackage: " + str(package) +
                 "\n\tpath: " + path)

    sage_name = module_name + ".sage"
    python_name = module_name + ".sage.py"
    module_py_dest = module_name + ".py"

    if package is not None:
        path_from_package_name = package.replace('.', os.sep)
        path = os.path.join(path, path_from_package_name)

    sage_path = os.path.abspath(os.path.join(path, sage_name))
    python_path = os.path.abspath(os.path.join(path, python_name))
    module_py_path = os.path.abspath(os.path.join(path, module_py_dest))

    logging.debug(f"Checking for sage file at: {sage_path}")

    if os.path.isfile(sage_path):
        sage_cmd = shutil.which("sage")
        if not sage_cmd:
            raise EnvironmentError("The 'sage' executable not found in PATH.")
        try:
            subprocess.run([sage_cmd, "--preparse", sage_path], check=True)
            if os.path.exists(python_path):
                os.replace(python_path, module_py_path)
        except subprocess.CalledProcessError as e:
            logging.error(f"Sage preparse failed for {sage_path}: {e}")
            raise
    elif os.path.isfile(module_py_path):
        logging.info(f"Using already preparsed file: {module_py_path}")
    else:
        raise FileNotFoundError(f"Neither {sage_path} nor {module_py_path} found.")

    # Standardize the module name for importlib
    full_module_name = f"{package}.{module_name}" if package else module_name

    if full_module_name in sys.modules:
        return importlib.reload(sys.modules[full_module_name])
    return importlib.import_module(full_module_name, package=package)

        
