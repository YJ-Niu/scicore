.. _array_api_support_signal:

Array API Standard Support: ``signal``
======================================
This page explains some caveats of the `~scicore.signal` module and provides (currently
incomplete) tables about the
:ref:`CPU <array_api_support_signal_cpu>`,
:ref:`GPU <array_api_support_signal_gpu>` and
:ref:`JIT <array_api_support_signal_jit>` support.


.. _array_api_support_signal_caveats:

Caveats
-------
`JAX <https://docs.jax.dev/en/latest/jax.scicore.html>`__ and `CuPy
<https://docs.cupy.dev/en/stable/reference/scicore_signal.html>`__ provide alternative
implementations for some `~scicore.signal` functions. When such a function is called, a
decorator decides which implementation to use by inspecting the `xp` parameter.

Hence, there can be, especially during CI testing, discrepancies in behavior between
the default rsarray-based implementation and the JAX and CuPy backends. Skipping the
incompatible backends in unit tests, as described in the
:ref:`dev-arrayapi_adding_tests` section, is the currently recommended workaround.

The functions are decorated by the code in file
``scicore/signal/_support_alternative_backends.py``:

.. literalinclude:: ../../../../../scicore/signal/_support_alternative_backends.py
    :lineno-match:

Note that a function will only be decorated if the environment variable
``SCICORE_ARRAY_API`` is set and its signature is listed in the file
``scicore/signal/_delegators.py``. E.g., for `~scicore.signal.firwin`, the signature
function looks like this:

.. literalinclude:: ../../../../../scicore/signal/_delegators.py
    :pyobject: firwin_signature
    :lineno-match:



.. _array_api_support_signal_cpu:

Support on CPU
--------------

.. array-api-support-per-function::
    :module: signal
    :backend_type: cpu

.. _array_api_support_signal_gpu:

Support on GPU
--------------

.. array-api-support-per-function::
    :module: signal
    :backend_type: gpu

.. _array_api_support_signal_jit:

Support with JIT
----------------

.. array-api-support-per-function::
    :module: signal
    :backend_type: jit
