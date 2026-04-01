import anthropic
import os
import json
import re
import time
import httpx
from pathlib import Path
from typing import Callable

from anthropic import APIStatusError, APIError, APIConnectionError, APITimeoutError


BASE_DIR = Path(r"C:\Python Projects\UnityPlanner\Prompt")
RESULTS_DIR = BASE_DIR / "Results"


client = anthropic.Anthropic(
    api_key=os.environ.get("DEVELOPMENT_KEY"),
    timeout=httpx.Timeout(connect=30, read=600, write=30, pool=30),
)


def ask_claude(user_prompt: str, verbose: bool = True, max_retries: int = 5) -> str:
    if not user_prompt or not user_prompt.strip():
        raise ValueError("ask_claude: 프롬프트가 비어 있습니다.")

    system_prompt = (BASE_DIR / "System.txt").read_text(encoding="utf-8")

    for attempt in range(1, max_retries + 1):
        try:
            result = ""
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=128000,
                system=system_prompt,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": user_prompt}],
                    }
                ],
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
            ) as stream:
                for text in stream.text_stream:
                    if verbose:
                        print(text, end="", flush=True)
                    result += text

            if verbose:
                print()
            return result

        except APIStatusError as e:
            # 429: rate limit, 529: overloaded, 5xx: 서버 에러
            # 200 + overloaded 같은 비정상 케이스도 포함
            retryable = (
                e.status_code == 429
                or e.status_code == 529
                or e.status_code >= 500
                or "overloaded" in str(e.message).lower()
            )
            print(f"\n  [APIStatusError {e.status_code}: {e.message}]")
            if retryable and attempt < max_retries:
                wait = _backoff(attempt, e)
                print(f"  [{wait:.1f}초 후 재시도 ({attempt}/{max_retries})]")
                time.sleep(wait)
            else:
                raise

        except APITimeoutError as e:
            # 요청 타임아웃 (connect / read timeout)
            print(f"\n  [Timeout: {e}]")
            if attempt < max_retries:
                wait = _backoff(attempt)
                print(f"  [{wait:.1f}초 후 재시도 ({attempt}/{max_retries})]")
                time.sleep(wait)
            else:
                raise

        except APIConnectionError as e:
            # DNS 실패, 연결 거부, SSL 에러, 스트림 중 연결 끊김 등
            print(f"\n  [ConnectionError: {e}]")
            if attempt < max_retries:
                wait = _backoff(attempt)
                print(f"  [{wait:.1f}초 후 재시도 ({attempt}/{max_retries})]")
                time.sleep(wait)
            else:
                raise

        except APIError as e:
            # 위에서 안 잡힌 기타 API 에러 (catch-all)
            print(f"\n  [APIError: {e}]")
            if attempt < max_retries:
                wait = _backoff(attempt)
                print(f"  [{wait:.1f}초 후 재시도 ({attempt}/{max_retries})]")
                time.sleep(wait)
            else:
                raise

    return ""


def _backoff(attempt: int, error=None) -> float:
    """지수 백오프 + jitter. 429면 Retry-After 헤더 존중."""
    if error and isinstance(error, APIStatusError) and error.status_code == 429:
        # Retry-After 헤더가 있으면 그 값 사용
        retry_after = getattr(error, "response", None)
        if retry_after is not None:
            header = retry_after.headers.get("retry-after")
            if header:
                try:
                    return float(header) + random.uniform(0, 1)
                except ValueError:
                    pass
    return min(2 ** attempt + random.uniform(0, 1), 60)


def save_result(file_name: str, content: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{file_name}.txt"
    path.write_text(content, encoding="utf-8")
    return path


def load_result(file_name: str) -> str:
    path = RESULTS_DIR / f"{file_name}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def self_reflect(file_name: str, reference: str) -> str:
    template = (BASE_DIR / "Self_Reflection.txt").read_text(encoding="utf-8")
    prompt = template.replace("{FILE_NAME}", file_name)
    prompt = prompt.replace("{REFERENCE}", reference)
    return ask_claude(prompt)


# ── JSON 파싱 유틸리티 ──────────────────────────────────────────

def extract_json(text: str) -> dict | list | None:
    """LLM 응답에서 JSON 블록을 추출하여 파싱한다."""
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{", text)
    if brace_match:
        start = brace_match.start()
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break

    bracket_match = re.search(r"\[", text)
    if bracket_match:
        start = bracket_match.start()
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "[":
                depth += 1
            elif text[i] == "]":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break

    return None


def parse_milestones(project_text: str) -> list[dict]:
    data = extract_json(project_text)
    if data is None:
        raise ValueError("프로젝트 결과물에서 JSON을 파싱할 수 없습니다.")

    if isinstance(data, dict) and "project" in data:
        return data["project"]
    if isinstance(data, list):
        return data

    raise ValueError(f"예상치 못한 프로젝트 JSON 구조: {list(data.keys()) if isinstance(data, dict) else type(data)}")


def parse_epics(epic_text: str) -> list[dict]:
    data = extract_json(epic_text)
    if data is None:
        raise ValueError("에픽 결과물에서 JSON을 파싱할 수 없습니다.")

    if isinstance(data, dict) and "milestone" in data:
        return data["milestone"]
    if isinstance(data, list):
        return data

    raise ValueError(f"예상치 못한 에픽 JSON 구조: {list(data.keys()) if isinstance(data, dict) else type(data)}")


# ── 프롬프트 로딩 / 생성 ────────────────────────────────────────

def load_prompt(category: str, replacements: dict[str, str] | None = None) -> str:
    folder = BASE_DIR / category
    user_prompt = (folder / f"{category} Template.txt").read_text(encoding="utf-8")

    if replacements:
        for key, value in replacements.items():
            user_prompt = user_prompt.replace(key, value)

    return user_prompt


def generate_milestone(reference: str = "") -> str:
    user_prompt = load_prompt("Milestone", {
        "{REFERENCE}": reference,
    })
    return ask_claude(user_prompt)


def generate_epic(
    milestone_num: int,
    milestone_description: str,
    reference: str = "",
) -> str:
    user_prompt = load_prompt("Epic", {
        "{MILESTONE_NUM}": str(milestone_num),
        "{MILESTONE_DESCRIPTION}": milestone_description,
        "{REFERENCE}": reference,
    })
    return ask_claude(user_prompt)


def generate_task(
    milestone: str,
    epic: str,
    epic_description: str,
    reference: str = "",
) -> str:
    user_prompt = load_prompt("Task", {
        "{MILESTONE}": milestone,
        "{EPIC}": epic,
        "{EPIC_DESCRIPTION}": epic_description,
        "{REFERENCE}": reference,
    })
    return ask_claude(user_prompt)


# ── Self-Reflection & Revision ──────────────────────────────────

def reflect_and_revise(
    display_name: str,
    save_name: str,
    original: str,
    base_reference: str,
    generator: Callable[[str], str],
) -> str:
    print(f"  [ Self-Reflection: {display_name} ]")
    reflection = self_reflect(file_name=display_name, reference=original)
    save_result(f"{save_name} - Self Reflection", reflection)

    if not reflection or not reflection.strip():
        print(f"  [ Revision 건너뜀: Self-Reflection 결과가 비어 있음 ]")
        return original

    print(f"  [ Revision: {display_name} ]")

    # revision 시에는 상위 컨텍스트를 제외하고
    # 이전 결과물 + 피드백만 reference로 제공
    revision_reference = (
        f"[이전 생성 결과물]\n{original}\n\n---\n\n"
        f"[피드백]\n{reflection}\n\n"
        f"**지시사항**: 위 피드백을 적극적으로 반영하여, 이전 생성 결과물을 수정 및 개선해서 다시 작성해 주세요."
    )

    revised = generator(revision_reference)

    if not revised or not revised.strip():
        print(f"  [ Revision 결과가 비어 있어 원본 유지 ]")
        return original

    save_result(save_name, revised)
    return revised


# ── 메인 파이프라인 ─────────────────────────────────────────────

def main():
    # ===== 1단계: 프로젝트 → 마일스톤 =====
    print("=" * 60)
    print("[ Milestone Prompt ]")
    print("=" * 60)
    base_milestone_ref = ""
    project_result = generate_milestone(reference=base_milestone_ref)
    save_result("Project", project_result)

    project_result = reflect_and_revise(
        display_name="프로젝트 계획",
        save_name="Project",
        original=project_result,
        base_reference=base_milestone_ref,
        generator=lambda ref: generate_milestone(reference=ref),
    )

    milestones = parse_milestones(project_result)
    print(f"\n>>> 파싱된 마일스톤 수: {len(milestones)}")
    for ms in milestones:
        print(f"    - [{ms['id']}] {ms['milestone']}")

    # ===== 2단계: 마일스톤 → 에픽 =====
    for ms in milestones:
        m_id = ms["id"]
        m_name = ms["milestone"]
        m_desc = ms["description"]

        print(f"\n{'=' * 60}")
        print(f"[ Epic Prompt - Milestone {m_id}: {m_name} ]")
        print(f"{'=' * 60}")

        project_ref = load_result("Project")
        epic_result = generate_epic(
            milestone_num=m_id,
            milestone_description=m_desc,
            reference=project_ref,
        )
        save_result(f"Milestone {m_id}", epic_result)

        epic_result = reflect_and_revise(
            display_name=f"마일스톤 {m_id}",
            save_name=f"Milestone {m_id}",
            original=epic_result,
            base_reference="",
            generator=lambda ref, _id=m_id, _desc=m_desc: generate_epic(
                milestone_num=_id,
                milestone_description=_desc,
                reference=ref,
            ),
        )

        epics = parse_epics(epic_result)
        print(f"\n>>> 마일스톤 {m_id}의 파싱된 에픽 수: {len(epics)}")
        for ep in epics:
            print(f"    - [{ep['id']}] {ep['epic']}")

        # ===== 3단계: 에픽 → 태스크 =====
        for ep in epics:
            e_id = ep["id"]
            e_name = ep["epic"]
            e_desc = ep["description"]

            print(f"\n  [ Task Prompt - Milestone {m_id} / Epic {e_id}: {e_name} ]")

            project_ref = load_result("Project")
            epic_ref = load_result(f"Milestone {m_id}")
            combined_ref = f"{project_ref}\n\n---\n\n{epic_ref}"

            task_result = generate_task(
                milestone=str(m_id),
                epic=str(e_id),
                epic_description=e_desc,
                reference=combined_ref,
            )
            save_result(f"Epic {m_id}-{e_id}", task_result)

            task_result = reflect_and_revise(
                display_name=f"에픽 {e_id}",
                save_name=f"Epic {m_id}-{e_id}",
                original=task_result,
                base_reference="",
                generator=lambda ref, _m=m_id, _e=e_id, _ed=e_desc: generate_task(
                    milestone=str(_m),
                    epic=str(_e),
                    epic_description=_ed,
                    reference=ref,
                ),
            )


if __name__ == "__main__":
    main()