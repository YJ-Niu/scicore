# DO NOT RENAME THIS FILE
# This is a hook for array_api_extra/src/array_api_extra/_lib/_compat.py
# to override functions of array_api_compat.

from .array_api_compat import *  # noqa: F403
from scicore._lib._array_api_override import array_namespace as scicore_array_namespace

# overrides array_api_compat.array_namespace inside array-api-extra
array_namespace = scicore_array_namespace  # type: ignore[assignment]
