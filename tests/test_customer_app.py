"""Check the customer screen and request lookup, end to end, without a real model."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

import database

APP = str(Path(__file__).resolve().parents[1] / "customer_app.py")
FAQ_ANSWER = "Freeze the card in the app and contact support."


def prediction(intent, score):
    return {"query": "q", "predicted_intent": intent, "confidence_score": score,
            "top_intents": [(intent, score), ("card_arrival", 0.02)],
            "model_name": "test model", "model_runtime_ms": 1.0}


class GetRequestTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = Path(self.directory.name) / "test.db"
        database.initialize_database(self.db)
        self.faq = database.add_faq("lost_or_stolen_card", "Q", FAQ_ANSWER, "team", True, self.db)

    def test_missing_request_is_none(self):
        self.assertIsNone(database.get_request(99, self.db))

    def test_request_without_review_has_empty_review_fields(self):
        rid = database.save_request("q", "lost_or_stolen_card", 0.5, self.faq, "sent to staff",
                                    "pending_review", db_path=self.db)
        found = database.get_request(rid, self.db)
        self.assertEqual(found["status"], "pending_review")
        self.assertIsNone(found["final_response"])

    def test_reviewed_request_shows_the_final_response(self):
        rid = database.save_request("q", "lost_or_stolen_card", 0.5, self.faq, "sent to staff",
                                    "pending_review", db_path=self.db)
        database.save_review(rid, "edited", "Custom reply.", db_path=self.db)
        found = database.get_request(rid, self.db)
        self.assertEqual((found["status"], found["final_response"]), ("edited", "Custom reply."))


class CustomerAppTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = Path(self.directory.name) / "app.db"
        database.initialize_database(self.db)
        database.add_faq("lost_or_stolen_card", "Q", FAQ_ANSWER, "team", True, self.db)
        env = mock.patch.dict(os.environ, {"BANKASSIST_DB_PATH": str(self.db)})
        env.start()
        self.addCleanup(env.stop)
        load = mock.patch("classifier.load_model", return_value=object())
        load.start()
        self.addCleanup(load.stop)
        import streamlit
        streamlit.cache_resource.clear()

    def run_app(self, intent, score, question="my card was stolen"):
        with mock.patch("classifier.predict", return_value=prediction(intent, score)):
            app = AppTest.from_file(APP, default_timeout=30).run()
            app.text_area[0].set_value(question)
            app.button[0].click().run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_confident_question_is_answered_from_the_approved_faq(self):
        app = self.run_app("lost_or_stolen_card", 0.97)
        self.assertEqual(app.success[0].value, FAQ_ANSWER)
        self.assertEqual(database.get_request(1, self.db)["status"], "answered")

    def test_low_confidence_goes_to_staff_and_shows_a_request_number(self):
        app = self.run_app("lost_or_stolen_card", 0.60)
        self.assertIn("request number is **1**", app.warning[0].value)
        self.assertEqual(database.get_request(1, self.db)["status"], "pending_review")

    def test_intent_without_an_approved_faq_goes_to_staff(self):
        self.run_app("change_pin", 0.99)
        self.assertEqual(database.get_request(1, self.db)["status"], "pending_review")

    def test_empty_question_is_not_saved(self):
        app = self.run_app("lost_or_stolen_card", 0.97, question="   ")
        self.assertIn("type a question", app.warning[0].value)
        self.assertIsNone(database.get_request(1, self.db))

    def test_review_loop_customer_sees_the_staff_answer(self):
        self.run_app("lost_or_stolen_card", 0.60)
        with mock.patch("classifier.predict", return_value=prediction("lost_or_stolen_card", 0.6)):
            app = AppTest.from_file(APP, default_timeout=30).run()
            app.number_input[0].set_value(1)
            app.button[1].click().run()
            self.assertIn("Still waiting", app.info[0].value)
            database.save_review(1, "edited", "Staff wrote this.", db_path=self.db)
            app.button[1].click().run()
        self.assertEqual(app.success[0].value, "Staff wrote this.")

    def test_rejected_request_shows_a_referral_message(self):
        self.run_app("lost_or_stolen_card", 0.60)
        database.save_review(1, "rejected", db_path=self.db)
        with mock.patch("classifier.predict", return_value=prediction("lost_or_stolen_card", 0.6)):
            app = AppTest.from_file(APP, default_timeout=30).run()
            app.number_input[0].set_value(1)
            app.button[1].click().run()
        self.assertIn("contact support", app.warning[0].value)

    def test_unknown_request_number(self):
        with mock.patch("classifier.predict", return_value=prediction("change_pin", 0.9)):
            app = AppTest.from_file(APP, default_timeout=30).run()
            app.number_input[0].set_value(42)
            app.button[1].click().run()
        self.assertIn("No request", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
