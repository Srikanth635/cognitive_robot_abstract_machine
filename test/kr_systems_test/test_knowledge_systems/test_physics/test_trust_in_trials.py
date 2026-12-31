"""
A trial with the estimated friction and mass shows the law, and not the estimate.
"""

from kr_systems import Standing, Trust
from kr_systems.knowledge_systems.physics.mujoco.trials import GripTrial
from kr_systems.knowledge_systems.physics import GripForecast
from kr_systems.knowledge_systems.physics.forecasts import Case


def test_a_trial_does_not_confirm_the_estimates_that_it_is_made_of(informed_physics):
    grip = informed_physics.forecast(
        forecast_type=GripForecast, thing="hammer", setting=40.0
    )
    evidence = GripTrial(forecast=grip, case=Case.WORST).try_out()
    assert evidence.is_simulation and grip.said_by in evidence.rests_on
    assert grip.standing is Standing.OPEN and grip.trust is Trust.GUESSED
    grip.compare(went_well=True, source="a robot", is_simulation=False)
    assert grip.trust is Trust.SEEN
