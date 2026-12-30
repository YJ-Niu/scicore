import rsarray as np
import scicore.fft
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


__ua_domain__ = "rsarray.scicore.fft"


_implements = {
    scicore.fft.fft: fft,
    scicore.fft.fft2: fft2,
    scicore.fft.fftn: fftn,
    scicore.fft.ifft: ifft,
    scicore.fft.ifft2: ifft2,
    scicore.fft.ifftn: ifftn,
    scicore.fft.rfft: rfft,
    scicore.fft.rfft2: rfft2,
    scicore.fft.rfftn: rfftn,
    scicore.fft.irfft: irfft,
    scicore.fft.irfft2: irfft2,
    scicore.fft.irfftn: irfftn,
    scicore.fft.hfft: hfft,
    scicore.fft.hfft2: hfft2,
    scicore.fft.hfftn: hfftn,
    scicore.fft.ihfft: ihfft,
    scicore.fft.ihfft2: ihfft2,
    scicore.fft.ihfftn: ihfftn,
    scicore.fft.dct: dct,
    scicore.fft.idct: idct,
    scicore.fft.dctn: dctn,
    scicore.fft.idctn: idctn,
    scicore.fft.dst: dst,
    scicore.fft.idst: idst,
    scicore.fft.dstn: dstn,
    scicore.fft.idstn: idstn,
    scicore.fft.fht: fht,
    scicore.fft.ifht: ifht
}


def __ua_function__(method, args, kwargs):
    fn = _implements.get(method)
    return (fn(*args, **kwargs) if fn is not None
            else NotImplemented)
