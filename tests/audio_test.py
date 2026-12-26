"""Dry checks for sound: the levels the layers get, the layers themselves and the capture that follows the scene."""
from pathlib import Path
from types import SimpleNamespace
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"studio"))
import audio
from audio import Analyser, FFT_SIZE, Loopback, spectrum, uses_audio
from compositor import random_color
from engine import Renderer, defaults, normalize
from geometry import KEYS, NAMES, POSITIONS, LEFT, WIDTH, SMART
from studio import Studio

RATE = 48000


def tone(*parts):
    return tuple(sum(level*math.sin(math.tau*hz*n/RATE) for hz,level in parts) for n in range(FFT_SIZE))


# The transform with numpy and the one without it give the same magnitudes.
wave = tone((94,.7),(3000,.05))
assert max(abs(a-b) for a,b in zip(audio.fft(wave),audio.slow_fft(wave))) < 1e-9
# Sixteen bands up to 8 kHz. Treble is lifted by 4.5 dB an octave above 1 kHz and silence stays silence.
bands, bass, mid, high = spectrum(tone((60,.3),(1000,.03),(6000,.03)),RATE)
assert len(bands) == 16 and bands[1] > .8 and bands[15] > bands[9] > .4 and bass > .8 > mid
assert spectrum((0.,)*FFT_SIZE,RATE) == ([0.]*16,0.,0.,0.)


def play(analyser, seconds, levels, start=0., kick=None, loud=.3):
    """Feed steady band levels thirty times a second, with an optional bass kick every `kick` seconds."""
    state, beats = None, 0
    for n in range(int(seconds*30)):
        now = start+n/30
        hit = kick is not None and now%kick < .07
        frame = [min(1.,level+(.3 if hit and band < 3 else 0)) for band,level in enumerate(levels)]
        state = analyser.feed(now,frame,frame[1],frame[7],frame[13],loud*(2 if hit else 1),loud*.5)
        beats += state["audio.peak_at"] == now
    return state, beats


# Silence shows nothing: no levels, no beat, no change of the random colours.
state, beats = play(Analyser(),2,[0.]*16,loud=0.)
assert max(state["audio.bands"]) == state["audio.volume"] == 0 and beats == 0 and state["audio.roll"] == 0
# A quiet track and one with little treble still use the whole keyboard: each band has its own range. Only the
# faintest bands, a few decibels above nothing, are held back so that noise is not shown as music.
quiet = [.3,.34,.34,.36,.33,.31,.29,.26,.21,.18,.17,.14,.1,.08,.07,.07]
analyser = Analyser()
play(analyser,6,quiet)
peaks = [0.]*16
for n in range(90):
    swing = [level+.1*math.sin(n*.9+band) for band,level in enumerate(quiet)]
    state = analyser.feed(6+n/30,swing,swing[1],swing[7],swing[13],.05,.03)
    peaks = [max(a,b) for a,b in zip(peaks,state["audio.bands"])]
assert min(peaks[:12]) > .9 and min(peaks) > .5, peaks
# A steady tone settles: once it is the usual level, it fills about half of a band and no more.
state, _ = play(Analyser(),12,[.6]*16)
assert max(state["audio.bands"]) < .65
# A kick twice a second is counted beat for beat, and the random colours change with each one.
state, beats = play(Analyser(),10,[.5]*16,kick=.5)
assert 18 <= beats <= 21 and state["audio.roll"] == beats, (beats,state["audio.roll"])
# Music without a beat still changes the colours, every two seconds. Its start out of silence is the only beat.
state, beats = play(Analyser(),9,[.5]*16)
assert beats == 1 and state["audio.roll"] == 5
# History for the travelling wave and the spectrogram: newest first, fixed lengths.
assert len(state["audio.history"]) == audio.HISTORY and len(state["audio.rows"]) == audio.ROWS_KEPT
assert abs(state["audio.row_count"]-9/audio.ROW_PERIOD) <= 2 and len(state["audio.rows"][0]) == 16

# Which scenes listen: a sound layer, a binding or a trigger, a shader that names a level. A switched-off layer does not.
solid = {"kind":"solid","on":True}
assert not uses_audio([solid]) and not uses_audio([{"kind":"audio_wave","on":False}])
assert uses_audio([solid,{"kind":"group","on":True,"children":[{"kind":"audio_beat","on":True}]}])
assert uses_audio([{**solid,"bindings":[{"param":"opacity","source":"audio.bass"}]}]) and uses_audio([{**solid,"trigger":"audio"}])
assert uses_audio([{"kind":"custom_shader","on":True,"shader":"(bass, 0, 0, 1)"}])
assert not uses_audio([{"kind":"custom_shader","on":True,"shader":"(x, 0, 0, 1)"}])


def picture(layer, state, now=50.):
    """Brightness of every key for one sound layer over black."""
    scene = normalize({"colorMode":"smooth","layers":[{"kind":"solid","color":"#000000"},layer]})
    frame = Renderer(scene).render(0,(),now,state)
    return [max(frame[3*key:3*key+3]) for key in range(len(KEYS))], frame


x = [(POSITIONS[key][0]-LEFT)/WIDTH for key in range(len(KEYS))]
rows = [key["row"] for key in KEYS]
base = {"audio.bands":[0.]*16,"audio.bass":0.,"audio.mid":0.,"audio.high":0.,"audio.volume":0.,"audio.left":0.,"audio.right":0.,
        "audio.left.peak":0.,"audio.right.peak":0.,"audio.peak_at":-100.,"audio.history":(0.,)*96,
        "audio.rows":((0.,)*16,)*72,"audio.row_count":0,"audio.roll":3,"audio.roll_at":-100.}
kinds = ("audio_stereo","audio_wave","audio_bands","audio_waterfall","audio_beat")
# Nothing lights up in silence or with the capture off.
for kind in kinds:
    assert not any(picture({"kind":kind},base)[0]) and not any(picture({"kind":kind},{})[0]), kind
# Stereo: a loud left channel reaches the left edge, a quiet right one stays near the middle, the held peak is one column.
lit, _ = picture({"kind":"audio_stereo"},{**base,"audio.left":.95,"audio.right":.25,"audio.right.peak":.7})
assert all(lit[key] > 100 for key in range(len(KEYS)) if .05 < x[key] < .45)
assert not any(lit[key] for key in range(len(KEYS)) if x[key] > .96) and any(lit[key] > 200 for key in range(len(KEYS)) if .88 < x[key] < .93)
# Wave: a burst that is 0.6 s old has left the middle and stands half way to both edges.
history = tuple(.9 if 15 <= n < 21 else 0. for n in range(96))
lit, _ = picture({"kind":"audio_wave"},{**base,"audio.history":history})
edge = [abs(x[key]-.5)*2 for key in range(len(KEYS))]
assert all(lit[key] > 100 for key in range(len(KEYS)) if .45 < edge[key] < .55)
assert not any(lit[key] for key in range(len(KEYS)) if edge[key] < .3 or edge[key] > .7)
# Colour organ: bass on the left third, the middle in the centre, treble on the right.
for zone,name in enumerate(("audio.bass","audio.mid","audio.high")):
    lit, _ = picture({"kind":"audio_bands"},{**base,name:.9})
    assert {min(2,int(x[key]*3)) for key in range(len(KEYS)) if lit[key]} == {zone}, name
# Spectrogram: the top row is the spectrum now, a row below shows an earlier moment, and `reverse` turns it over.
now_bands = [0.]*16; now_bands[2] = .9
earlier = tuple(.9 if band == 8 else 0. for band in range(16))
history = tuple(earlier if 4 <= n < 6 else (0.,)*16 for n in range(72))
state = {**base,"audio.bands":now_bands,"audio.rows":history,"audio.row_count":0}
lit, _ = picture({"kind":"audio_waterfall"},state)
left, right = [key for key in range(len(KEYS)) if int(x[key]*16) == 2], [key for key in range(len(KEYS)) if int(x[key]*16) == 8]
assert {rows[key] for key in left if lit[key]} == {0} and {rows[key] for key in right if lit[key]} == {3}
lit, _ = picture({"kind":"audio_waterfall","reverse":True},state)
assert {rows[key] for key in left if lit[key]} == {5} and {rows[key] for key in right if lit[key]} == {2}
# Beat: the whole keyboard flashes and is dark again when the layer's life is over.
flash = {"kind":"audio_beat","life":300}
assert min(picture(flash,{**base,"audio.peak_at":49.95})[0]) > 100 and not any(picture(flash,{**base,"audio.peak_at":49.6})[0])
# Random colours: a colour for every key, another one after the next change, the same on every run.
full = {**base,"audio.left":1.,"audio.right":1.}
_, first = picture({"kind":"audio_stereo","random":True},full)
_, again = picture({"kind":"audio_stereo","random":True},full)
_, later = picture({"kind":"audio_stereo","random":True},{**full,"audio.roll":4})
colours = {first[3*key:3*key+3] for key in range(len(KEYS))}
assert first == again != later and len(colours) > 90 and random_color(5,3) == random_color(5,3) != random_color(6,3)
# In the middle of a change the colour is between the old one and the new one.
_, between = picture({"kind":"audio_stereo","random":True},{**full,"audio.roll":4,"audio.roll_at":49.94})
assert between not in (first,later)
# The spectrum of colours across the keyboard is the other choice; without either flag the palette is used.
_, rainbow = picture({"kind":"audio_stereo","rainbow":True},full)
_, plain = picture({"kind":"audio_stereo","color":"#FF0000","color2":"#FF0000"},full)
leading = {max(range(3),key=lambda channel: rainbow[3*key+channel]) for key in range(len(KEYS))}
assert leading == {0,1,2} and all(plain[3*key] and not plain[3*key+1] and not plain[3*key+2] for key in range(len(KEYS)))

# Every sound preset is dark-floored in silence, moves with music and lights the numpad as well as the letters.
pad = set(SMART["numpad"])
for scene in (item for item in defaults() if uses_audio(item["layers"])):
    assert "Музыка" in scene["tags"], scene["id"]
    renderer, analyser, frames, state = Renderer(scene), Analyser(), [], {}
    for n in range(240):
        now = 100+n/60
        if n%2 == 0:
            kick = now%.5 < .07
            levels = [max(0.,min(1.,.4+.25*math.sin(now*3+band*.7)+(.3 if kick and band < 3 else 0))) for band in range(16)]
            loud = .2+.1*math.sin(now*2)+(.2 if kick else 0)
            state = analyser.feed(now,levels,levels[1],levels[7],levels[13],loud,.2+.1*math.cos(now*1.4)+(.2 if kick else 0))
        renderer.render(n*1000/60%scene["duration"],(),now,{**state,"elapsed_ms":n*1000/60})
        frames.append(renderer.clean_frame)
    def level(keys):
        return sum(max(frame[3*key:3*key+3]) for frame in frames[60:] for key in keys)/len(frames[60:])/len(keys)
    assert len(set(frames)) > 100, scene["id"]
    assert level(pad) > 25 and level(pad) > .3*level([key for key in range(len(KEYS)) if key not in pad]), (scene["id"],level(pad))

# The capture follows the scene: on while the shown scene listens or the monitor asks for it, off otherwise.
calls = []
app = SimpleNamespace(audio=SimpleNamespace(on=False,enable=lambda on: (calls.append(on),setattr(app.audio,"on",on))),
                      audio_manual=False,audio_scene=False,scene=normalize({"layers":[{"kind":"solid"}]}))
Studio.sync_audio(app); assert calls == [] and not app.audio_scene
app.scene = next(item for item in defaults() if item["id"] == "music-wave")
Studio.sync_audio(app); Studio.sync_audio(app); assert calls == [True] and app.audio_scene
app.scene = normalize({"layers":[{"kind":"solid"}]})
Studio.sync_audio(app); assert calls == [True,False]
app.audio_manual = True
Studio.sync_audio(app); assert calls == [True,False,True] and not app.audio_scene
# Switching on and off in a row leaves one capture thread that the last call decides about.
loopback = Loopback(lambda data: None)
loopback.run = lambda stop: stop.wait(5)
for on in (True,False,True,False,True):
    loopback.enable(on)
assert loopback.on and loopback.thread.is_alive()
loopback.enable(False); loopback.thread.join(1)
assert not loopback.on and not loopback.thread.is_alive()
print("PASS: band levels with their own range, silence, beats and colour changes, sound layers, random colours, "
      "sound presets on the whole keyboard, capture that follows the scene")
