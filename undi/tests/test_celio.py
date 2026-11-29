import pytest
import numpy as np
from undi import MuonNuclearInteraction

angtom=1.0e-10 # m
a=4.0 # some lattice constant, in Angstrom

small_atoms = [

    {'Position': np.array([0., 0., 0.]),
     'Label': 'mu'},

    {'Position': np.array([0.0    ,    0.5   ,     0.5])*angtom*a,
     'Label': '93Nb'
    },

    {'Position': np.array([0.5    ,    0.0   ,     0.5])*angtom*a,
     'Label': '6Li',
    },

    {'Position': np.array([0.5    ,    0.5   ,     0.0])*angtom*a,
     'Label': '123Sb',
    },

    {'Position': np.array([0.5    ,    0.5   ,     0.5])*angtom*a,
    'Label': '149Sm',
    },

]





def test_small_system():

    steps = 100
    t = np.linspace(0, 16e-6, steps)

    NS = MuonNuclearInteraction(small_atoms, log_level='info')

    np.random.seed(12)
    dpthin = NS.celio_on_steroids(t,  k=1, single_precision=False, algorithm='light')

    np.random.seed(12)
    spthin = NS.celio_on_steroids(t,  k=1, single_precision=True, algorithm='light')

    np.random.seed(12)
    dpfast = NS.celio_on_steroids(t,  k=1, single_precision=False, algorithm='fast')

    np.random.seed(12)
    spfast = NS.celio_on_steroids(t,  k=1, single_precision=True, algorithm='fast')

    np.testing.assert_allclose(spfast, dpfast, atol=1e-6)

    np.testing.assert_allclose(spfast, spthin, atol=1e-6)
    np.testing.assert_allclose(dpfast, dpthin, atol=1e-6)

@pytest.mark.parametrize('algorithm', ['fast', 'light', 'fat'])
def test_single_precision_agrees_with_double(algorithm):
    """The float32 evolution of the C++ algorithms gives the same polarization, within single precision accuracy."""
    pytest.importorskip({'fast': 'fast_quantum', 'light': 'fast_quantum_light', 'fat': 'fast_quantum_blas'}[algorithm])
    t = np.linspace(0, 16e-6, 100)
    NS = MuonNuclearInteraction(small_atoms, log_level='info')

    np.random.seed(12)
    double = NS.celio_on_steroids(t, k=1, single_precision=False, algorithm=algorithm)
    np.random.seed(12)
    single = NS.celio_on_steroids(t, k=1, single_precision=True, algorithm=algorithm)
    np.testing.assert_allclose(single, double, atol=1e-5)
