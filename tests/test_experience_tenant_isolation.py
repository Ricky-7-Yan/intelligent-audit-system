"""Synthetic enforced-mode regressions for shared experience/candidate stores."""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI

from config import SECURITY_CONFIG
from services.agent_runtime import AgentRuntime
from services.evaluation_orchestrator import ComponentEvaluationOrchestrator
from services.evaluation_repository import EvaluationRunRepository
from services.experience_curator import ExperienceCurator
from services.harness_control import HarnessControlPlane
from services.http_middleware import SecurityAuditMiddleware
from services.security import AuditEventStore, Principal, bind_request_context, reset_request_context
from services.skill_registry import SkillRegistry
from web import main


class ExperienceTenantIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="synthetic-tenant-memory-")))
        self.skills = SkillRegistry()
        self.skills.log_file = self.root / "skills" / "runs.jsonl"
        self.skills.log_file.parent.mkdir()
        self.addCleanup(self.skills._executor.shutdown, wait=True, cancel_futures=True)
        self.runtime = AgentRuntime(self.skills)
        self.runtime.runtime_dir = self.root / "runtime"
        self.runtime.runtime_dir.mkdir()
        self.runtime.event_log = self.runtime.runtime_dir / "events.jsonl"
        self.evaluations = EvaluationRunRepository(self.root / "evaluations")
        kwargs = {"task_lookup": self.runtime.get_task} if "task_lookup" in inspect.signature(ExperienceCurator).parameters else {}
        self.curator = ExperienceCurator(self.root / "experiences", **kwargs)
        self.harness = HarnessControlPlane(self.root / "harness")
        evaluator = ComponentEvaluationOrchestrator(self.runtime, self.evaluations, self.skills)
        for name, dependency in (
            ("agent_runtime", self.runtime), ("skill_registry", self.skills),
            ("experience_curator", self.curator), ("component_evaluator", evaluator),
            ("evaluation_repository", self.evaluations), ("harness_control", self.harness),
        ):
            stack.enter_context(patch.object(main, name, dependency))
        stack.enter_context(patch.dict(SECURITY_CONFIG, {
            "mode": "enforced", "default_tenant": "synthetic-default", "rate_limit_per_minute": 10000,
            "api_tokens": {
                f"{tenant}-{role}": {"subject": f"{tenant}-{role}", "tenant_id": tenant, "roles": [role]}
                for tenant in ("synthetic-alpha", "synthetic-beta", "synthetic-default")
                for role in ("auditor", "reviewer")
            },
        }))
        app = FastAPI()
        app.add_middleware(SecurityAuditMiddleware, audit_events=AuditEventStore(self.root / "events.jsonl", signing_key="synthetic-key"))
        endpoints = (
            ("/api/agent/tasks", main.agent_task_create_api, ["POST"]),
            ("/api/agent/tasks", main.agent_tasks_api, ["GET"]),
            ("/api/agent/tasks/{task_id}", main.agent_task_detail_api, ["GET"]),
            ("/api/agent/tasks/{task_id}/run", main.agent_task_run_api, ["POST"]),
            ("/api/agent/tasks/{task_id}/curate", main.agent_task_curate_api, ["POST"]),
            ("/api/agent/experience", main.agent_experience_api, ["GET"]),
            ("/api/agent/experience/{experience_id}/review", main.agent_experience_review_api, ["POST"]),
            ("/api/agent/harness", main.agent_harness_api, ["GET"]),
            ("/api/agent/harness/candidates/{candidate_id}/evaluate", main.harness_candidate_evaluate_api, ["POST"]),
            ("/api/agent/harness/candidates/{candidate_id}/review", main.harness_candidate_review_api, ["POST"]),
            ("/api/agent/harness/candidates/{candidate_id}", main.harness_candidate_archive_api, ["DELETE"]),
        )
        for path, endpoint, methods in endpoints:
            app.add_api_route(path, endpoint, methods=methods)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://synthetic")
        self.addAsyncCleanup(self.client.aclose)
        self.objective = "Review SYNTHETIC_TENANT_SENTINEL vendor payment approvals segregation duties"
        created = await self.call("POST", "/api/agent/tasks", json={"objective": self.objective})
        self.assertEqual(created.status_code, 200, created.text)
        self.task = created.json()["task"]
        ran = await self.call("POST", f"/api/agent/tasks/{self.task['task_id']}/run", json={"max_steps": 8})
        self.assertEqual(ran.status_code, 200, ran.text)
        curated = await self.call("POST", f"/api/agent/tasks/{self.task['task_id']}/curate")
        self.assertEqual(curated.status_code, 200, curated.text)
        self.record = curated.json()["experience"]
        reviewed = await self.review("synthetic-alpha-reviewer", "approved", self.record)
        self.assertEqual(reviewed.status_code, 200, reviewed.text)
        self.record = reviewed.json()["experience"]
        self.record_path = self.curator._path(self.record["experience_id"])

    async def call(self, method, path, user="synthetic-alpha-auditor", **kwargs):
        headers = kwargs.pop("headers", {})
        if user:
            headers["Authorization"] = f"Bearer {user}"
        return await self.client.request(method, path, headers=headers, **kwargs)

    async def review(self, user, decision, record):
        headers = {"If-Match": record["review_etag"]} if record.get("review_etag") else {}
        return await self.call("POST", f"/api/agent/experience/{record['experience_id']}/review", user,
                               headers=headers, json={"decision": decision, "reviewer": "Untrusted display label",
                                                      "comment": "Synthetic internal opinion"})

    async def listing(self, user):
        response = await self.call("GET", "/api/agent/experience", user)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["experiences"]

    async def test_report_controls_remain_denied_before_the_store(self):
        self.assertEqual((await self.call("GET", "/api/agent/experience", None)).status_code, 401)
        tasks = await self.call("GET", "/api/agent/tasks", "synthetic-beta-auditor")
        self.assertEqual(tasks.json()["tasks"], [])
        for method, suffix in (("GET", ""), ("POST", "/curate")):
            response = await self.call(method, f"/api/agent/tasks/{self.task['task_id']}" + suffix, "synthetic-beta-auditor")
            self.assertEqual(response.status_code, 404, response.text)
        self.assertEqual((await self.review("synthetic-beta-auditor", "rejected", self.record)).status_code, 403)

    async def test_foreign_tenant_cannot_list_approved_or_unfiltered_experiences(self):
        for suffix in ("", "?status=approved&limit=1"):
            with self.subTest(suffix=suffix):
                response = await self.call("GET", "/api/agent/experience" + suffix, "synthetic-beta-auditor")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["experiences"], [])

    async def test_foreign_reviewer_cannot_change_or_learn_a_version_of_the_lesson(self):
        before = self.record_path.read_bytes()
        for decision in ("rejected", "approved"):
            with self.subTest(decision=decision):
                response = await self.review("synthetic-beta-reviewer", decision, self.record)
                self.assertEqual(response.status_code, 404, response.text)
                self.assertNotIn("etag", response.headers)
                self.assertEqual(self.record_path.read_bytes(), before)
        self.assertEqual((await self.listing("synthetic-alpha-auditor"))[0]["status"], "approved")

    async def test_lessons_are_injected_only_into_their_own_tenant(self):
        for user, expected in (("synthetic-alpha-auditor", [self.record["experience_id"]]), ("synthetic-beta-auditor", [])):
            with self.subTest(user=user):
                response = await self.call("POST", "/api/agent/tasks", user, json={"objective": self.objective})
                self.assertEqual(response.status_code, 200, response.text)
                task = response.json()["task"]
                self.assertEqual([row["experience_id"] for row in task["applied_lessons"]], expected)
                self.assertEqual([row["experience_id"] for row in task["context"].get("experience_lessons", [])], expected)

    async def test_legacy_ownership_is_resolved_from_a_visible_task_not_the_default_tenant(self):
        raw = json.loads(self.record_path.read_text(encoding="utf-8"))
        raw.pop("tenant_id", None)
        raw.pop("project_id", None)
        encoded = json.dumps(raw)
        self.record_path.write_text(encoded, encoding="utf-8")
        self.assertEqual([row["experience_id"] for row in await self.listing("synthetic-alpha-auditor")], [raw["experience_id"]])
        for user in ("synthetic-beta-auditor", "synthetic-default-auditor"):
            with self.subTest(user=user):
                self.assertEqual(await self.listing(user), [])
        self.assertEqual(self.record_path.read_text(encoding="utf-8"), encoded)

    async def test_orphan_legacy_lessons_are_not_implicitly_public(self):
        raw = json.loads(self.record_path.read_text(encoding="utf-8"))
        for key in ("tenant_id", "project_id", "task_id"):
            raw.pop(key, None)
        self.record_path.write_text(json.dumps(raw), encoding="utf-8")
        for user in ("synthetic-alpha-auditor", "synthetic-beta-auditor", "synthetic-default-auditor"):
            with self.subTest(user=user):
                self.assertEqual(await self.listing(user), [])

    def candidate(self):
        tokens = bind_request_context(Principal("synthetic-alpha-auditor", "synthetic-alpha", ("auditor",), frozenset({"*"}), "bearer"), "synthetic-seed")
        try:
            return self.harness.create_candidate({"title": "Synthetic tenant-private hypothesis"})
        finally:
            reset_request_context(tokens)

    async def test_harness_listing_and_counts_do_not_leak_other_tenants(self):
        candidate = self.candidate()
        rejected = await self.call("POST", f"/api/agent/harness/candidates/{candidate['candidate_id']}/review",
                                   "synthetic-alpha-reviewer", json={"decision": "reject"})
        self.assertEqual(rejected.status_code, 200, rejected.text)
        own = (await self.call("GET", "/api/agent/harness")).json()["harness"]
        self.assertEqual(own["candidate_count"], 1)
        self.assertEqual(own["rejected_count"], 1)
        response = await self.call("GET", "/api/agent/harness", "synthetic-beta-auditor")
        self.assertEqual(response.status_code, 200)
        result = response.json()["harness"]
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["event_count"], 0)
        self.assertEqual(result["rejected_count"], 0)

    async def test_harness_foreign_reject_simulation_and_archive_have_no_effect(self):
        candidate = self.candidate()
        path = self.harness.candidate_dir / f"{candidate['candidate_id']}.json"
        before = path.read_bytes()
        endpoint = f"/api/agent/harness/candidates/{candidate['candidate_id']}"
        for method, suffix, user, body in (
            ("POST", "/review", "synthetic-beta-reviewer", {"decision": "reject"}),
            ("POST", "/evaluate", "synthetic-beta-auditor", {"baseline": {"overall_score": 0.1}, "held_in": {"overall_score": 0.9}, "held_out": {"overall_score": 0.9}}),
            ("DELETE", "", "synthetic-beta-auditor", None),
        ):
            with self.subTest(suffix=suffix):
                # Deletion requires delete:agent independently of tenant scope.
                if method == "DELETE":
                    with patch.dict(SECURITY_CONFIG["api_tokens"][user], {"permissions": ["delete:agent"]}):
                        response = await self.call(method, endpoint, user)
                else:
                    response = await self.call(method, endpoint + suffix, user, json=body)
                self.assertEqual(response.status_code, 404, response.text)
                self.assertEqual(path.read_bytes(), before)

    async def test_harness_legacy_unowned_candidate_is_hidden_even_from_default_tenant(self):
        candidate = self.candidate()
        candidate.pop("tenant_id", None)
        path = self.harness.candidate_dir / f"{candidate['candidate_id']}.json"
        encoded = json.dumps(candidate)
        path.write_text(encoded, encoding="utf-8")
        for user in ("synthetic-alpha-auditor", "synthetic-beta-auditor", "synthetic-default-auditor"):
            with self.subTest(user=user):
                result = (await self.call("GET", "/api/agent/harness", user)).json()["harness"]
                self.assertEqual(result["candidates"], [])
        self.assertEqual(path.read_text(encoding="utf-8"), encoded)

    async def test_explicit_malformed_experience_owner_is_not_a_default_tenant_record(self):
        raw = json.loads(self.record_path.read_text(encoding="utf-8"))
        for owner in (None, "", False, 0, [], {}):
            raw["tenant_id"] = owner
            encoded = json.dumps(raw)
            self.record_path.write_text(encoded, encoding="utf-8")
            with self.subTest(owner=owner):
                self.assertEqual(await self.listing("synthetic-default-auditor"), [])
                self.assertEqual((await self.review("synthetic-default-reviewer", "rejected", self.record)).status_code, 404)
                created = await self.call("POST", "/api/agent/tasks", "synthetic-default-auditor", json={"objective": self.objective})
                self.assertEqual(created.status_code, 200, created.text)
                self.assertEqual(created.json()["task"]["applied_lessons"], [])
                self.assertEqual(self.record_path.read_text(encoding="utf-8"), encoded)

    async def test_caller_supplied_approved_lessons_cannot_bypass_store_ownership(self):
        forged = {"experience_id": self.record["experience_id"], "status": "approved", "lesson": {"do": ["Synthetic injected instruction"]}}
        response = await self.call("POST", "/api/agent/tasks", "synthetic-beta-auditor",
                                   json={"objective": "Unrelated isolated workflow", "context": {"experience_lessons": [forged]}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["task"]["applied_lessons"], [])
        self.assertNotIn("experience_lessons", response.json()["task"]["context"])
