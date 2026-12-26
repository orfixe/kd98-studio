"""Shared-mode Windows WASAPI loopback, a windowed FFT and steady signals for the layers."""

from array import array
from collections import deque
import ctypes as c
import math
import struct
import sys
import threading
import time
import uuid


FFT_SIZE = 2048
WINDOW = tuple(.5-.5*math.cos(math.tau*i/(FFT_SIZE-1)) for i in range(FFT_SIZE))
BITS = int(math.log2(FFT_SIZE))
ORDER = tuple(int(f"{i:0{BITS}b}"[::-1],2) for i in range(FFT_SIZE))
KERNELS = tuple(tuple(complex(math.cos(-math.tau*j/size),math.sin(-math.tau*j/size)) for j in range(size//2))
                for size in (2**i for i in range(1,BITS+1)))


FAST = []


def fft(samples):
    # numpy does the same transform about forty times faster; it is optional and loaded on first use.
    if not FAST:
        try:
            import numpy
            FAST.extend((numpy, numpy.array(WINDOW)))
        except ImportError:
            FAST.append(None)
    if FAST[0] is not None:
        numpy, window = FAST
        return (numpy.abs(numpy.fft.rfft(numpy.asarray(samples)*window))[:FFT_SIZE//2]*(4/FFT_SIZE)).tolist()
    return slow_fft(samples)


def slow_fft(samples):
    data = [complex(samples[i]*WINDOW[i],0) for i in ORDER]
    for weights in KERNELS:
        half = len(weights)
        for start in range(0,FFT_SIZE,half*2):
            for offset, weight in enumerate(weights):
                a,b = start+offset,start+offset+half
                first,second = data[a],data[b]*weight
                data[a],data[b]=first+second,first-second
    return [abs(value)*4/FFT_SIZE for value in data[:FFT_SIZE//2]]


def spectrum(samples, rate):
    magnitudes = fft(samples)
    def band(low,high,tilt=0.):
        first = max(1,math.ceil(low*FFT_SIZE/rate))
        last = max(first+1,math.ceil(high*FFT_SIZE/rate))
        magnitude = max(magnitudes[first:last],default=0)
        return min(1.,max(0.,(20*math.log10(max(magnitude,1e-6))+62+tilt)/62))
    # Music carries less and less energy towards the treble: the bands stop at 8 kHz and gain
    # 4.5 dB an octave above 1 kHz, so the right side of the keyboard has something to show.
    bins = [42*(8000/42)**(i/16) for i in range(17)]
    return ([band(a,b,4.5*max(0.,math.log2(math.sqrt(a*b)/1000))) for a,b in zip(bins,bins[1:])],
            band(40,150),band(150,2100),band(2100,10000,9.))


sumprod = getattr(math, "sumprod", None) or (lambda a, b: sum(x*y for x, y in zip(a, b)))
HISTORY = 96        # loudness samples kept for the travelling wave, HISTORY_RATE a second
HISTORY_RATE = 30
ROWS_KEPT = 72      # band frames kept for the spectrogram, one every ROW_PERIOD seconds
ROW_PERIOD = .05


class Analyser:
    """Turns raw band levels into signals a layer can show as they are.

    Each band is stretched between its own usual level and its own loudest moments,
    both followed slowly: a quiet track and a track without treble still use the whole
    keyboard, a loud one still moves, and silence stays dark. Levels rise at once and
    fall smoothly. A beat is a jump of the bass above its own running average.
    """

    def __init__(self):
        self.at = None
        self.bands = [0.]*16
        self.tones = [0., 0., 0.]
        self.ceilings = [.6]*19  # 16 bands, then bass, middle and treble
        self.means = [0.]*19
        self.loud_mean = 0.
        self.loudest = .3
        self.average = self.previous = 0.
        self.beat_at = -100.
        self.roll = 0           # counts the changes of the random colours
        self.roll_at = -100.
        self.left_peak = self.right_peak = 0.
        self.history = deque([0.]*HISTORY, maxlen=HISTORY)
        self.history_at = self.row_at = None
        self.loud_hold = 0.
        self.rows = deque([(0.,)*16]*ROWS_KEPT, maxlen=ROWS_KEPT)
        self.row_hold = [0.]*16
        self.row_count = 0

    def feed(self, now, bands, bass, mid, high, left, right):
        dt = 0. if self.at is None else min(.25, max(0., now-self.at))
        self.at = now
        values = (*bands, bass, mid, high)
        follow = 1-math.exp(-dt/3)
        self.means = [mean+(value-mean)*follow for value, mean in zip(values, self.means)]
        self.ceilings = [max(value, ceiling-.04*dt, .15) for value, ceiling in zip(values, self.ceilings)]
        values = [min(1., max(0., (value-.9*mean)/max(.12, ceiling-.9*mean)))
                  for value, mean, ceiling in zip(values, self.means, self.ceilings)]
        bands, (raw_bass, mid, high) = values[:16], values[16:]
        fall = 2.6*dt
        self.bands = [max(new, old-fall) for new, old in zip(bands, self.bands)]
        self.tones = [max(new, old-fall*1.2) for new, old in zip((raw_bass, mid, high), self.tones)]
        # The same gain on both channels keeps the stereo balance.
        self.loud_mean += (max(left, right)-self.loud_mean)*follow
        self.loudest = max(left, right, self.loudest-.03*dt, .1)
        low = .6*self.loud_mean
        span = max(.08, self.loudest-low)
        left, right = min(1., max(0., (left-low)/span)), min(1., max(0., (right-low)/span))
        volume = max(left, right)
        self.left_peak, self.right_peak = max(left, self.left_peak-.7*dt), max(right, self.right_peak-.7*dt)
        self.average += (raw_bass-self.average)*(1-math.exp(-dt/.9))
        if (raw_bass > .4 and raw_bass > self.average+.1 and raw_bass-self.previous > .03
                and now-self.beat_at > .2):
            self.beat_at = now
        # Random colours change with every beat, and every two seconds when the music has none.
        if self.beat_at == now or (volume > .05 and now-self.roll_at > 2):
            self.roll += 1
            self.roll_at = now
        self.previous = raw_bass
        self.loud_hold = max(self.loud_hold, volume)
        if self.history_at is None or now-self.history_at > 1.:
            self.history_at = now
        while now-self.history_at >= 1/HISTORY_RATE:
            self.history_at += 1/HISTORY_RATE
            self.history.appendleft(self.loud_hold)
            self.loud_hold = volume
        self.row_hold = [max(a, b) for a, b in zip(self.row_hold, bands)]
        if self.row_at is None or now-self.row_at > 1.:
            self.row_at = now
        while now-self.row_at >= ROW_PERIOD:
            self.row_at += ROW_PERIOD
            self.rows.appendleft(tuple(self.row_hold))
            self.row_hold = bands
            self.row_count += 1
        bass, mid, high = self.tones
        return {"audio.bands": self.bands, "audio.bass": bass, "audio.mid": mid, "audio.high": high,
                "audio.volume": volume, "audio.peak_at": self.beat_at, "audio.left": left, "audio.right": right,
                "audio.left.peak": self.left_peak, "audio.right.peak": self.right_peak,
                "audio.history": tuple(self.history), "audio.rows": tuple(self.rows),
                "audio.row_count": self.row_count, "audio.roll": self.roll, "audio.roll_at": self.roll_at}


def uses_audio(layers):
    """Whether any enabled layer of a scene needs the sound of the PC."""
    for layer in layers:
        if not layer.get("on", True):
            continue
        shader = layer.get("shader", "") if layer["kind"] == "custom_shader" else ""
        if (layer["kind"].startswith("audio_") or layer.get("trigger") == "audio"
                or any(item["source"].startswith("audio.") for item in layer.get("bindings", ()))
                or any(word in shader for word in ("bass", "mid", "high", "volume", "audio."))
                or uses_audio(layer.get("children", ()))):
            return True
    return False


def guid(text):
    return (c.c_ubyte*16).from_buffer_copy(uuid.UUID(text).bytes_le)


CLSID = guid("BCDE0395-E52F-467C-8E3D-C4579291692E")
ENUM = guid("A95664D2-9614-4F35-A746-DE8DB63617E6")
AUDIO = guid("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2")
CAPTURE = guid("C8ADBD64-E71E-48A0-A4DE-185C395CD317")
VOLUME = guid("5CDF2C82-841E-4546-9722-0CF74078229A")
POINTER = c.c_void_p
INT = c.c_uint32
HRESULT = c.c_int32


def check(result):
    if result < 0:
        raise OSError(f"WASAPI 0x{result & 0xffffffff:08X}")


def call(pointer, index, result, arguments, *values):
    table = c.cast(pointer,c.POINTER(c.POINTER(POINTER))).contents
    return c.WINFUNCTYPE(result,POINTER,*arguments)(table[index])(pointer,*values)


def query(pointer,index,arguments,*values):
    check(call(pointer,index,HRESULT,arguments,*values))


class Restart(Exception):
    """The default output device changed: connect to the new one."""


class Loopback:
    def __init__(self, receive):
        self.receive = receive
        self.guard = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.status = ""

    @property
    def on(self):
        return bool(self.thread and self.thread.is_alive() and not self.stop.is_set())

    def enable(self,on):
        with self.guard:
            if not on:
                self.stop.set()
                return
            if self.thread and self.thread.is_alive():
                if not self.stop.is_set():
                    return
                self.thread.join(1.5)
            # Each thread has its own event, so one that is still stopping cannot be revived.
            self.stop = threading.Event()
            self.thread=threading.Thread(target=self.run,args=(self.stop,),daemon=True,name="WASAPI loopback")
            self.thread.start()

    def run(self,stop):
        if sys.platform != "win32":
            self.status = "WASAPI доступен в Windows."
            return
        self.status = "Подключение к системному звуку…"
        while not stop.is_set():
            try:
                self.capture(stop)
            except Restart:
                continue
            except (OSError, ValueError, c.ArgumentError) as error:
                # A device that went away or is not ready yet: try again, the scene still wants sound.
                self.status = str(error)
                stop.wait(2)
        if stop is self.stop:
            self.status = ""

    def capture(self,stop):
        ole = c.OleDLL("ole32")
        ole.CoTaskMemFree.argtypes=(POINTER,)
        ole.CoTaskMemFree.restype=None
        ole.CoInitializeEx(None,0)
        interfaces = []
        format_ptr=POINTER()
        out=c.POINTER(POINTER)
        def new():
            value=POINTER()
            interfaces.append(value)
            return value
        def default_output():
            device,name=POINTER(),POINTER()
            query(enumerator,4,(c.c_int,c.c_int,out),0,1,c.byref(device))
            try:
                query(device,5,(out,),c.byref(name))
                try:
                    return c.wstring_at(name.value)
                finally:
                    ole.CoTaskMemFree(name)
            finally:
                call(device,2,INT,())
        client=POINTER()
        try:
            enumerator,device = new(),new()
            ole.CoCreateInstance(c.byref(CLSID),None,23,c.byref(ENUM),c.byref(enumerator))
            query(enumerator,4,(c.c_int,c.c_int,out),0,1,c.byref(device))
            current=default_output()
            client=new()
            query(device,3,(POINTER,INT,POINTER,out),c.byref(AUDIO),23,None,c.byref(client))
            query(client,8,(out,),c.byref(format_ptr))
            tag,channels,rate,_,align,bits,extra = struct.unpack("<HHIIHHH",c.string_at(format_ptr,18))
            if tag==0xfffe and extra>=22:
                tag=struct.unpack("<I",c.string_at(format_ptr.value+24,4))[0]
            sample = {(3,32):("f",1),(1,16):("h",32768),(1,32):("i",2147483648)}.get((tag,bits))
            if not sample or not channels or align != bits//8*channels:
                raise ValueError(f"Формат аудиоустройства не поддерживается ({bits} бит).")
            char,scale = sample
            query(client,3,(c.c_int,INT,c.c_int64,c.c_int64,POINTER,POINTER),
                  0,0x20000,1_000_000,0,format_ptr,None)
            capture=new()
            query(client,14,(POINTER,out),c.byref(CAPTURE),c.byref(capture))
            microphone,volume = new(),new()
            try:
                query(enumerator,4,(c.c_int,c.c_int,out),1,1,c.byref(microphone))
                query(microphone,3,(POINTER,INT,POINTER,out),c.byref(VOLUME),23,None,c.byref(volume))
            except OSError:
                pass
            query(client,10,())
            self.status="Системный звук"
            queue=deque(maxlen=FFT_SIZE)
            analyser=Analyser()
            left=right=0.
            last_samples=analysis=0.
            checked=time.monotonic()
            half=.5/scale
            frames,flags,count = INT(),INT(),INT()
            while not stop.wait(.012):
                now=time.monotonic()
                query(capture,5,(c.POINTER(INT),),c.byref(count))
                while count.value:
                    memory=POINTER()
                    query(capture,3,(out,c.POINTER(INT),c.POINTER(INT),POINTER,POINTER),
                          c.byref(memory),c.byref(frames),c.byref(flags),None,None)
                    try:
                        count_frames = frames.value
                        if memory and count_frames and not flags.value&2:
                            data=array(char)
                            data.frombytes(c.string_at(memory,count_frames*align))
                            first=data[0::channels]
                            second=data[1::channels] if channels>1 else first
                            lsum,rsum=sumprod(first,first),sumprod(second,second)
                            if math.isfinite(lsum) and math.isfinite(rsum):
                                queue.extend([(a+b)*half for a,b in zip(first,second)])
                                left=max(left,min(1,math.sqrt(lsum/count_frames)/scale*1.4))
                                right=max(right,min(1,math.sqrt(rsum/count_frames)/scale*1.4))
                            else:
                                queue.extend([0.]*min(FFT_SIZE,count_frames))
                        else:
                            queue.extend([0.]*min(FFT_SIZE,count_frames))
                        last_samples=now
                    finally:
                        query(capture,4,(INT,),frames.value)
                    query(capture,5,(c.POINTER(INT),),c.byref(count))
                if now-checked>2:
                    checked=now
                    if default_output()!=current:
                        raise Restart
                step=now-analysis
                if step<.028:  # every second pass of the 15.6 ms Windows timer
                    continue
                analysis=now
                if now-last_samples>.16:
                    queue.clear()
                bands,bass,mid,high = spectrum(tuple(queue),rate) if len(queue)==FFT_SIZE else ([0.]*16,0.,0.,0.)
                state=analyser.feed(now,bands,bass,mid,high,left,right)
                if volume:
                    muted=c.c_int()
                    if call(volume,15,HRESULT,(c.POINTER(c.c_int),),c.byref(muted))>=0:
                        state["mic_muted"]=bool(muted.value)
                self.receive(state)
                decay=.76**(min(step,.25)/.05)
                left*=decay
                right*=decay
        finally:
            if client:
                call(client,11,HRESULT,())
            if format_ptr:
                ole.CoTaskMemFree(format_ptr)
            for value in reversed(interfaces):
                if value:
                    call(value,2,INT,())
            ole.CoUninitialize()
