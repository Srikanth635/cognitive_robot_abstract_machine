"""
Lets the predicted events meet a world of CRAM's semantic digital twin.  What really happened is read from CRAM's own segmind.  Nothing in CRAM is
changed, and nothing is carried out from here.
"""

from .observing import SegmindObserver
from .streams import StreamObserver
from .watching import EventWatcher, Noticed
