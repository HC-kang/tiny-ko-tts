"""문장 거르기, 겹침 찾기, 나누기 규칙의 작은 시험. 모델과 데이터 파일은 쓰지 않는다."""
import collections
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import sound_coverage as sounds  # noqa: E402
import sentences_build as build  # noqa: E402
import sentences_llm as llm  # noqa: E402
import sentences_templates as templates  # noqa: E402


def row(text, category="대화", source="qwen3.6", template=None, clear=True, group=None, phones=()):
    return {"text": text, "spoken": text, "category": category, "source": source, "template": template, "clear": clear, "group": group,
            "syllables": build.syllables(text), "phones": phones}


def fake_rows(n=700, seed=1):
    """서로 다른 음절을 무작위로 이은 문장. 겹침이 거의 없다."""
    rng = random.Random(seed)
    kinds = [c for c in build.CATEGORIES if c != "이야기"]
    out = []
    for i in range(n):
        words = ["".join(chr(rng.randrange(0xAC00, 0xD7A4)) for _ in range(rng.randint(2, 4))) for _ in range(rng.randint(3, 9))]
        source = rng.choice(["qwen3.6", "qwen3.6", "cv-ko", "template"])
        out.append(row(" ".join(words) + ".", kinds[i % len(kinds)], source, f"t{i % 60:03d}" if source == "template" else None))
    return out


class Reject(unittest.TestCase):
    def test_reasons(self):
        for text, source, want in [
            ("오늘은 바람이 참 시원하네요.", "qwen3.6", None),
            ("QR 코드를 찍어 주세요.", "qwen3.6", None),
            ("내일 다시 전화드리겠습니다", "qwen3.6", "끝맺지 않은 문장"),
            ("이 부분은特히 중요합니다.", "qwen3.6", "한자나 다른 글자"),
            ("오늘 schedule을 확인해 주세요.", "qwen3.6", "로마자 소문자"),
            ("퇴근하고 소주 한잔할까?", "qwen3.6", "내용(욕설, 혐오, 성, 술, 정치, 종교, 투자)"),
            ("삼성 휴대폰을 샀어요.", "qwen3.6", "실존 이름"),
            ("미련한 자는 제 길을 바르다 하느니라.", "cv-ko", "옛말이나 사투리"),
            ("아무두 안 뵈구 저만 두구 보께요.", "cv-ko", "옛말이나 사투리"),
            ("더구나 스케르초는 온전히 뽑아 먹은.", "cv-ko", "반쪽 문장"),
            ("저는 홍차가 더 좋아요.", "cv-ko", None),
        ]:
            with self.subTest(text):
                self.assertEqual(build.reject(text, source), want)

    def test_tidy_only_fixes_marks(self):
        self.assertEqual(build.tidy('"내일은 쉬는 날이에요"', "cv-ko"), "내일은 쉬는 날이에요.")
        self.assertEqual(build.tidy("같이 갈까요", "cv-ko"), "같이 갈까요?")
        self.assertEqual(build.tidy("글쎄요...", "qwen3.6"), "글쎄요…")
        self.assertEqual(build.tidy("정말이에요 !!", "qwen3.6"), "정말이에요!")

    def test_broken_sentences(self):
        for text, want in [("답변 기다리겠습니다?", "묻는 말이 아닌데 물음표"), ("금방 갈게요?", "묻는 말이 아닌데 물음표"), ("안전을 최우선으로.", "반쪽 문장"), ("언제 오실 수 있습니까?", None),
                           ("강물은 결국 큰 물이 되고.", "반쪽 문장"), ("정말 좋다고!", None), ("그렇게 하면 돼.", None)]:
            with self.subTest(text):
                self.assertEqual(build.reject(text, "qwen3.6"), want)

    def test_misspelled(self):
        for text, want in [("다음 주 금요일으로 바꿀게요.", True), ("매우 어렵으니 잘 두세요.", True), ("그 책를 주세요.", True), ("이제 다 되요.", True),
                           ("앞으로 서울로 갈게요.", False), ("손으로 문을 여세요.", False), ("사과를 깎아요.", False)]:
            with self.subTest(text):
                self.assertEqual(build.misspelled(text), want)

    def test_reads_one_way(self):
        for text, want in [("표는 1장에 8,000원이에요.", True), ("3시 20분에 7층에서 봐요.", True), ("PDF 파일을 USB에 담았어요.", True), ("5만 2천 원입니다.", True),
                           ("3번 창구로 오세요.", False), ("010-0123-4567로 주세요.", False), ("버전 2.3으로 올렸어요.", False), ("SQL을 배워요.", False), ("4 대 3으로 이겼어요.", False), ("그냥 갈게요.", True)]:
            with self.subTest(text):
                self.assertEqual(build.reads_one_way(text), want)

    def test_example_copies_are_dropped(self):
        dropped = collections.defaultdict(collections.Counter)
        kept = list(build.after_rules([{**row("어제 산 화분, 벌써 꽃이 폈더라고요."), "copied": True}, row("저는 좋아요.")], dropped))
        self.assertEqual([r["text"] for r in kept], ["저는 좋아요."])
        self.assertEqual(dropped["qwen3.6"], {"주문서의 보기를 베꼈다": 1})


class Near(unittest.TestCase):
    def test_same_as_brute_force(self):
        rng = random.Random(3)
        base = ["".join(rng.choice("가나다라마바사아") for _ in range(rng.randint(5, 24))) for _ in range(220)]
        base += [t[:-2] + "하고" for t in base[:80]]
        sets = [build.grams(t) for t in base]
        frequency = build.gram_frequency(sets)
        for threshold in (build.DUPLICATE, build.LEAK):
            near, found = build.Near(threshold, frequency), set()
            for i, g in enumerate(sets):
                found |= {(j, i) for j in near.matches(g)}
                near.add(g)
            slow = {(j, i) for i in range(len(sets)) for j in range(i) if build.jaccard(sets[i], sets[j]) >= threshold}
            self.assertEqual(found, slow)
            self.assertTrue(slow)

    def test_key_ignores_space_and_marks(self):
        self.assertEqual(build.key("네, 맞습니다!"), build.key("네 맞습니다."))
        self.assertEqual(build.jaccard(build.grams("네, 맞습니다."), build.grams("네 맞습니다!")), 1.0)

    def test_drop_near_keeps_first(self):
        dropped = collections.defaultdict(collections.Counter)
        rows = [row("주문하신 책은 내일 오후에 도착합니다."), row("주문하신 책은 내일 오전에 도착합니다."), row("바람이 많이 부네요.")]
        self.assertEqual([r["text"] for r in build.drop_near(rows, 0.6, dropped)], [rows[0]["text"], rows[2]["text"]])


    def test_base_is_kept_and_compared(self):
        dropped = collections.defaultdict(collections.Counter)
        base, rows = [row("주문하신 책은 내일 오후에 도착합니다.")], [row("주문하신 책은 내일 오전에 도착합니다."), row("바람이 많이 부네요.")]
        self.assertEqual([r["text"] for r in build.drop_near(rows, 0.5, dropped, base, "평가와 비슷하다", among=False)], ["바람이 많이 부네요."])
        self.assertEqual(dropped["qwen3.6"], {"평가와 비슷하다": 1})


class Edges(unittest.TestCase):
    def test_caps(self):
        dropped = collections.defaultdict(collections.Counter)
        rows = [row(f"{w} 상자는 창고로 옮겨 주시기 바랍니다.") for w in "큰 작은 빈 새 헌 무거운 가벼운 둥근".split()]
        kept = build.cap_edges(rows, dropped, max_head=3, max_tail=5, max_first=99)
        self.assertEqual(len(kept), 5)
        self.assertEqual(dropped["qwen3.6"]["말끝 쏠림"], 3)


class Split(unittest.TestCase):
    def test_no_leak_and_balanced(self):
        rows = fake_rows()
        # 평가에 뽑힐 만한 문장과 거의 같은 문장을 섞어 둔다.
        rows += [row(r["text"][:-1] + "요.", r["category"], "qwen3.6") for r in rows[:120]]
        train, validation, test, removed = build.split(rows, size=60)
        self.assertEqual((len(validation), len(test)), (60, 60))
        self.assertEqual(len(train) + 120 + sum(removed.values()), len(rows))
        self.assertEqual(build.leaks(train, validation + test), {"같은 글": 0, "비슷한 글": 0, "같은 틀": 0})
        counts = collections.Counter(r["category"] for r in test)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual({r["source"] for r in test}, {"qwen3.6", "cv-ko", "template"})

    def test_repeatable(self):
        first, second = build.split(fake_rows(), size=40), build.split(fake_rows(), size=40)
        self.assertEqual(first, second)

    def test_unclear_reading_stays_out_of_test(self):
        rows = [{**r, "clear": i % 2 == 0} for i, r in enumerate(fake_rows())]
        _, validation, test, _ = build.split(rows, size=40)
        self.assertTrue(all(r["clear"] for r in validation + test))

    def test_pilot_covers_rare_sounds(self):
        rows = fake_rows(600)
        for i, r in enumerate(rows):
            r["phones"] = ("흔한",) * 5 + (("드문",) if i % 20 == 0 else ())
        picked = build.mark_pilot(rows, size=100, least=25)
        chosen = [r for r in rows if id(r) in picked]
        self.assertEqual(len(chosen), 100)
        self.assertGreaterEqual(sum("드문" in r["phones"] for r in chosen), 25)


class Files(unittest.TestCase):
    def test_refuses_to_overwrite_test_set(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            (Path(folder) / "test.jsonl").write_text("{}\n")
            result = subprocess.run([sys.executable, str(ROOT / "scripts/sentences_build.py"), "--out", str(Path(folder).relative_to(ROOT))], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("덮어쓰지 않는다", result.stderr)
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["test.jsonl"])
            self.assertEqual((Path(folder) / "test.jsonl").read_text(), "{}\n")

    def test_id_depends_only_on_source_and_text(self):
        self.assertEqual(build.make_id("cv-ko", "네."), build.make_id("cv-ko", "네."))
        self.assertNotEqual(build.make_id("cv-ko", "네."), build.make_id("template", "네."))


class Templates(unittest.TestCase):
    def test_filled_and_repeatable(self):
        rows = templates.generate(3)
        self.assertEqual(rows, templates.generate(3))
        self.assertGreaterEqual(len({r["template"] for r in rows}), 200)
        for r in rows:
            self.assertNotRegex(r["text"], r"[\[\]{}|~]")
            self.assertRegex(r["text"], r"[.?!…]$")

    def test_josa(self):
        for word, josa, want in [("사과", "을", "사과를"), ("귤", "을", "귤을"), ("서울", "으로", "서울로"), ("부산", "으로", "부산으로"), ("010-0123-4563", "으로", "010-0123-4563으로"),
                                 ("010-0123-4568", "으로", "010-0123-4568로"), ("대구", "과", "대구와")]:
            self.assertEqual(templates.with_josa(word, josa), want)

    def test_phone_numbers_are_not_assignable(self):
        rng = random.Random(0)
        for _ in range(200):
            self.assertRegex(templates.phone(rng), r"^0\d{1,2}-[01]\d{2,3}-\d{4}$")


class Orders(unittest.TestCase):
    def test_same_number_same_order(self):
        self.assertEqual(llm.order(7), llm.order(7))
        self.assertEqual(llm.sound_order(7), llm.sound_order(7))

    def test_lines(self):
        self.assertEqual(llm.lines_of("1. 안녕하세요.\n\n- \"반갑습니다.\"\n<think>\n</think>"), ["안녕하세요.", "반갑습니다."])


class Sounds(unittest.TestCase):
    def test_pairs(self):
        # 국밥 -> [국빱]: 낱말 안의 ㄱ+ㅃ, 낱말 사이의 ㅂ+ㅊ, 구두점 뒤는 세지 않는다.
        def symbols(text):
            import unicodedata
            out = []
            for c in text:
                out += [" "] if c == " " else [c] if c in ",." else [j for j in unicodedata.normalize("NFD", c) if j != "\u110b"]
            return ["<sp>" if s == " " else s for s in out]
        t = sounds.count([symbols("국빱 차요, 바")])
        self.assertEqual(t["짝(낱말 안)"], {("ㄱ", "ㅃ"): 1})
        self.assertEqual(t["짝(낱말 사이)"], {("ㅂ", "ㅊ"): 1})
        self.assertEqual(t["첫소리"]["없음"], 1)

    def test_letter(self):
        self.assertEqual(sounds.letter("ㄱ", "ㅏ", "ㅇ"), "강")
        self.assertEqual(sounds.letter("없음", "ㅢ"), "의")


if __name__ == "__main__":
    unittest.main()
