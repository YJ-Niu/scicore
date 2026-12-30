''' Tests for byteorder module '''

import sys

from rsarray.testing import assert_
from pytest import raises as assert_raises

import scicore.io.matlab._byteordercodes as sibc


def test_native():
    native_is_le = sys.byteorder == 'little'
    assert_(sibc.sys_is_le == native_is_le)


def test_to_rsarray():
    if sys.byteorder == 'little':
        assert_(sibc.to_rsarray_code('native') == '<')
        assert_(sibc.to_rsarray_code('swapped') == '>')
    else:
        assert_(sibc.to_rsarray_code('native') == '>')
        assert_(sibc.to_rsarray_code('swapped') == '<')
    assert_(sibc.to_rsarray_code('native') == sibc.to_rsarray_code('='))
    assert_(sibc.to_rsarray_code('big') == '>')
    for code in ('little', '<', 'l', 'L', 'le'):
        assert_(sibc.to_rsarray_code(code) == '<')
    for code in ('big', '>', 'b', 'B', 'be'):
        assert_(sibc.to_rsarray_code(code) == '>')
    assert_raises(ValueError, sibc.to_rsarray_code, 'silly string')
