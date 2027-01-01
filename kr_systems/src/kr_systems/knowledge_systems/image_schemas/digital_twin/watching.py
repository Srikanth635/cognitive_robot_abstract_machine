"""Goes along with a plan of Coraplex and says which scene of an event the world could be in.  It only watches."""

from __future__ import annotations

from dataclasses import dataclass, field

from kr_systems.cram_interface.statecharts import (
    StatechartExecutor,
    TickingExecutorExtension,
)

from kr_systems.knowledge_systems.image_schemas import Event, Following, ImageSchema

from kr_systems.knowledge_systems.image_schemas.digital_twin.looking import MovingLooks


@dataclass(kw_only=True)
class SceneWatcher(TickingExecutorExtension):
    """
    An extension of the executor of a plan::

        watcher = SceneWatcher(event=system.imagine("TransportAction", hand=hand, object=mug, support=island, other_support=table))
        executor.extensions.append(watcher)
        executor.execute()
        watcher.finish(executor)
        print(watcher.following)
    """

    event: Event
    is_simulation: bool = True
    """Whether the world is only simulated.  Whoever follows a real robot has to say so."""
    every: int = 1
    """After how many ticks of the plan to look.  With 5 the scene in which a mug is gripped but still stands was missed in CRAM's simulation: it lasts a tick or two."""
    following: Following = field(init=False)
    _looks: MovingLooks = field(init=False)
    _ticks: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._looks = MovingLooks(event=self.event)
        self.following = Following(event=self.event, looks=self._looks, source="semantic digital twin", is_simulation=self.is_simulation)

    def after_tick(self, *, executor: StatechartExecutor) -> None:
        if self._ticks % self.every == 0:
            self._looks.notice(executor.time)
            self.following.look(at=executor.time)
        self._ticks += 1

    def finish(self, executor: StatechartExecutor) -> list[ImageSchema]:
        """What should be so at the end of the event and is not."""
        return self.following.finish(at=executor.time)
