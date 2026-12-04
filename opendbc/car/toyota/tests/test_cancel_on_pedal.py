"""Forced ACC cancel must not be suppressed on pedal input.

openpilot asks the car to cancel ACC when it is not enabled but the stock ACC is
still on.  On some Toyotas the PCM also cancels itself on brake, and a CAN-forced
cancel makes it show a momentary dash fault and chime (opendbc#1173).  Suppressing
that request on pedal input was tried and is unsafe: on at least the Lexus ES TSS2
the stock ACC then stays enabled after the brake is released.

These tests pin the safety behaviour: the cancel request must still reach the
controller on brake, gas, and no-pedal disengagements.  The chime/fault is a PCM
reaction to the cancel and is preferable to leaving ACC active.
"""

import unittest

from opendbc.car import Bus, structs
from opendbc.car.toyota.carcontroller import CarController
from opendbc.car.toyota.interface import CarInterface as ToyotaCarInterface
from opendbc.car.toyota.values import CAR, DBC

ACC_CONTROL_ADDRESS = 0x343


class FakeCarState:
  def __init__(self):
    self.out = structs.CarState()
    self.out.vEgo = 10.0
    self.out.vEgoRaw = 10.0
    self.out.aEgo = 0.0
    self.out.steeringTorque = 0.0
    self.out.steeringTorqueEps = 0
    self.out.steeringRateDeg = 0.0
    self.out.steeringAngleDeg = 0.0
    self.out.steeringAngleOffsetDeg = 0.0
    self.out.gearShifter = structs.CarState.GearShifter.drive
    self.out.cruiseState.enabled = True
    self.out.standstill = False
    self.out.brakePressed = False
    self.out.gasPressed = False
    self.lka_state = 1
    self.pcm_acc_status = 0
    self.acc_type = 0
    self.gvc = 0.0
    self.lkas_hud = {}
    self.pcm_follow_distance = 0


def make_car_control(enabled: bool, cancel: bool):
  cc = structs.CarControl()
  cc.enabled = enabled
  cc.latActive = enabled
  cc.longActive = False
  cc.cruiseControl.cancel = cancel
  cc.actuators.longControlState = structs.CarControl.Actuators.LongControlState.off
  return cc.as_reader()


class TestCancelOnPedal(unittest.TestCase):
  def setUp(self):
    self.CP = ToyotaCarInterface.get_non_essential_params(CAR.LEXUS_ES_TSS2)
    self.CP.openpilotLongitudinalControl = False
    self.CP.pcmCruise = True
    dbc = DBC[CAR.LEXUS_ES_TSS2][Bus.pt]
    self.controller = CarController({Bus.pt: dbc, Bus.cam: dbc}, self.CP, structs.CarParamsSP())
    self.car_state = FakeCarState()
    self.frame = 0

  def _update(self, enabled: bool, cancel: bool, brake: bool = False, gas: bool = False,
              cruise: bool = True) -> list:
    self.car_state.out.brakePressed = brake
    self.car_state.out.gasPressed = gas
    self.car_state.out.cruiseState.enabled = cruise
    self.frame += 1
    _, can_sends = self.controller.update(make_car_control(enabled, cancel), structs.CarControlSP(),
                                          self.car_state, self.frame * int(1e9 / 100))
    return [m for m in can_sends if m[0] == ACC_CONTROL_ADDRESS]

  def test_cancel_is_sent_without_a_pedal_override(self):
    self.assertTrue(self._update(enabled=False, cancel=True))

  def test_cancel_is_sent_on_brake(self):
    # safety: the brake must still be able to cancel stock ACC
    self.assertTrue(self._update(enabled=False, cancel=True, brake=True))

  def test_cancel_is_sent_on_gas(self):
    self.assertTrue(self._update(enabled=False, cancel=True, gas=True))

  def test_no_cancel_when_openpilot_is_enabled(self):
    self.assertFalse(self._update(enabled=True, cancel=False))

  def test_no_cancel_when_stock_acc_is_off(self):
    self.assertFalse(self._update(enabled=False, cancel=False, cruise=False))


if __name__ == "__main__":
  unittest.main()
