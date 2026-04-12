"""Consists of modules that can decode atari RAM into VGDL states.
"""

from decoders_atari.decoders.breakout_decoder import BreakoutDecoder

decoders = {
    "breakout": BreakoutDecoder,
}
