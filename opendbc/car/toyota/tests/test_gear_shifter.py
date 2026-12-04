"""Sequential (S) gear detection on TNGA-K Toyota/Lexus platforms.

Evidence: one real drive (2026-12-03, Lexus ES TSS2) where a paddle was pulled while in D. The car
reported GEAR_PACKET->GEAR = 3 (the DBC only knew 0=D, 1=S, 8=N, 16=R, 32=P), so CarState decoded
the shifter as unknown and car_specific raised wrongGear ("未挂入 D 挡"), disengaging openpilot for
the ~9 s the car stayed in sequential mode. During that window SPORT_GEAR reported S4 then S5.

Fix: map 3 to "S" as well. Cars with GEAR = 3 then decode to GearShifter.sport, which Toyota lists
in DRIVABLE_GEARS, so paddle shifts and the S gate no longer drop the engagement.
"""

import unittest

from opendbc.car import Bus, structs
from opendbc.car.interfaces import CarStateBase
from opendbc.car.toyota.interface import CarInterface as ToyotaCarInterface
from opendbc.car.toyota.values import CAR, DBC
from opendbc.can import CANDefine, CANParser

GearShifter = structs.CarState.GearShifter


class TestToyotaGearShifter(unittest.TestCase):
  def test_sequential_gear_decodes_as_sport(self):
    car_model = CAR.LEXUS_ES_TSS2
    can_define = CANDefine(DBC[car_model][Bus.pt])

    # TNGA-K reports the S gate as 3, older platforms use 1. Both must parse to "S".
    self.assertEqual(can_define.dv["GEAR_PACKET"]["GEAR"][1], "S")
    self.assertEqual(can_define.dv["GEAR_PACKET"]["GEAR"][3], "S")

    shifter = CarStateBase.parse_gear_shifter(can_define.dv["GEAR_PACKET"]["GEAR"][3])
    self.assertEqual(shifter, GearShifter.sport)
    self.assertIn(shifter, ToyotaCarInterface.DRIVABLE_GEARS)

  def test_paddle_shift_frame(self):
    car_model = CAR.LEXUS_ES_TSS2
    cp = CANParser(DBC[car_model][Bus.pt], [("GEAR_PACKET", 0)], 0)

    # Byte-for-byte frame captured when the paddle moved the car from D to S4.
    cp.update([(0, [(956, bytes.fromhex("0003000040800000"), 0)])])
    vl = cp.vl["GEAR_PACKET"]
    self.assertEqual(vl["GEAR"], 3)
    self.assertEqual(vl["SPORT_GEAR"], 4)
    self.assertEqual(CarStateBase.parse_gear_shifter("S"), GearShifter.sport)


if __name__ == "__main__":
  unittest.main()
