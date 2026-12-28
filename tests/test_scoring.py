"""받아쓰기 채점 시험. 받아쓰기 모델의 표기 버릇은 오류로 세지 않고, 진짜 틀린 소리는 센다."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from qc import compare


class Compare(unittest.TestCase):
    def test_spelling_habits_are_not_errors(self):
        for said, heard in (("종합 검진 예약 변경은 가능한가요?", "종합검진 예약 변경은 가능한가요?"), ("십구만 삼천육백 원이에요.", "193,600원이에요."), ("십구만 삼천육백 원이에요.", "1936,00원이에요."),
                            ("백오십 밀리그램 퍼 데시리터입니다.", "150mg·dL입니다."), ("백오십 밀리그램 퍼 데시리터입니다.", "150mg per deciliter입니다."), ("환기는 스물네 시간 가동됩니다.", "환기는 24시간 가동됩니다."), ("혈압이 백사십에 구십이에요.", "혈압이 140에 90이예요.")):
            with self.subTest(heard):
                self.assertEqual(compare(said, heard)[0], 0)

    def test_wrong_sounds_are_counted(self):
        for said, heard, wrong in (("맹장염이 의심되면", "냉장염이 의심되면", 1), ("붕대를 감아 드리겠습니다.", "분대를 감아 드리겠습니다.", 1), ("두통약을 드세요.", "", 7)):
            with self.subTest(heard):
                self.assertEqual(compare(said, heard)[0], wrong)


if __name__ == "__main__":
    unittest.main()
