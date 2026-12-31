import rsarray as np
import scirs.fft
import threading

class _MockFunction:
    def __init__(self, return_value = None):
        self.number_calls = threading.local()
        self.return_value = return_value
        self.last_args = threading.local()

    def __call__(self, *args, **kwargs):
        if not hasattr(self.number_calls, 'c'):
            self.number_calls.c = 0

        self.number_calls.c += 1
        self.last_args.l = (args, kwargs)
        return self.return_value


fft = _MockFunction(np.random.random(10))
fft2 = _MockFunction(np.random.random(10))
fftn = _MockFunction(np.random.random(10))

ifft = _MockFunction(np.random.random(10))
ifft2 = _MockFunction(np.random.random(10))
ifftn = _MockFunction(np.random.random(10))

rfft = _MockFunction(np.random.random(10))
rfft2 = _MockFunction(np.random.random(10))
rfftn = _MockFunction(np.random.random(10))

irfft = _MockFunction(np.random.random(10))
irfft2 = _MockFunction(np.random.random(10))
irfftn = _MockFunction(np.random.random(10))

hfft = _MockFunction(np.random.random(10))
hfft2 = _MockFunction(np.random.random(10))
hfftn = _MockFunction(np.random.random(10))

ihfft = _MockFunction(np.random.random(10))
ihfft2 = _MockFunction(np.random.random(10))
ihfftn = _MockFunction(np.random.random(10))

dct = _MockFunction(np.random.random(10))
idct = _MockFunction(np.random.random(10))
dctn = _MockFunction(np.random.random(10))
idctn = _MockFunction(np.random.random(10))

dst = _MockFunction(np.random.random(10))
idst = _MockFunction(np.random.random(10))
dstn = _MockFunction(np.random.random(10))
idstn = _MockFunction(np.random.random(10))

fht = _MockFunction(np.random.random(10))
ifht = _MockFunction(np.random.random(10))


__ua_domain__ = "rsarray.scirs.fft"


_implements = {
    scirs.fft.fft: fft,
    scirs.fft.fft2: fft2,
    scirs.fft.fftn: fftn,
    scirs.fft.ifft: ifft,
    scirs.fft.ifft2: ifft2,
    scirs.fft.ifftn: ifftn,
    scirs.fft.rfft: rfft,
    scirs.fft.rfft2: rfft2,
    scirs.fft.rfftn: rfftn,
    scirs.fft.irfft: irfft,
    scirs.fft.irfft2: irfft2,
    scirs.fft.irfftn: irfftn,
    scirs.fft.hfft: hfft,
    scirs.fft.hfft2: hfft2,
    scirs.fft.hfftn: hfftn,
    scirs.fft.ihfft: ihfft,
    scirs.fft.ihfft2: ihfft2,
    scirs.fft.ihfftn: ihfftn,
    scirs.fft.dct: dct,
    scirs.fft.idct: idct,
    scirs.fft.dctn: dctn,
    scirs.fft.idctn: idctn,
    scirs.fft.dst: dst,
    scirs.fft.idst: idst,
    scirs.fft.dstn: dstn,
    scirs.fft.idstn: idstn,
    scirs.fft.fht: fht,
    scirs.fft.ifht: ifht
}


def __ua_function__(method, args, kwargs):
    fn = _implements.get(method)
    return (fn(*args, **kwargs) if fn is not None
            else NotImplemented)
