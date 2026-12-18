from storage import load_data, save_data


def success(**data):
    return {"ok": True, "data": data}


def failure(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


def find(records, record_id):
    return next((record for record in records if record["id"] == record_id), None)


def valid_text(value):
    return isinstance(value, str) and bool(value.strip())




def next_id(records, prefix):
    used = {record["id"] for record in records}
    number = 1
    while f"{prefix}-{number:03d}" in used:
        number += 1
    return f"{prefix}-{number:03d}"



def list_issues(project_id: str, status: str | None = None) -> dict:
    """프로젝트의 이슈 목록을 조회하며 상태를 선택해 필터링할 수 있다."""
    # TODO(Q1): 프로젝트를 확인하고 해당 프로젝트의 이슈를 상태 조건으로 필터링한다.
    
    issue_list = []
    VALID_STATUSES = {"TODO", "IN_PROGRESS", "DONE"}

    # 데이터 가져오기
    data = load_data()

    # 프로젝트 id가 있는지 판별하고 없으면 failure 반환
    if find(data["projects"], project_id) is None:
        return failure("0001", "NOT_FOUND")

    if status not in VALID_STATUSES and status is not None:
        return failure("0002", "INVALID_INPUT")

    # 먼저 data 안의 issue를 모두 탐색
    for issue in data["issues"]:
        # project_id가 일치하는지 검사
        if issue["project_id"] == project_id:
            if status is None:
                issue_list.append(issue)
                
            else:
                if issue["status"] == status:
                    issue_list.append(issue)
        
    return success(issues=issue_list)

def create_issue(project_id: str, title: str, priority: str) -> dict:
    """프로젝트에 TODO 이슈를 등록한다. 우선순위는 LOW, MEDIUM, HIGH다."""
    # TODO(Q2): 프로젝트·제목·우선순위를 확인하고 TODO 이슈 한 건을 저장한다.

    VALID_PRIORITY = {"LOW", "MEDIUM", "HIGH"}

    new_issue = {}
    data = load_data()

    # 프로젝트 id가 있는지 판별하고 없으면 NOT_FOUND 반환
    if find(data["projects"], project_id) is None:
        return failure("0011", "NOT_FOUND")

    # 빈 제목이나 잘못된 우선순위에는 INVALID_INPUT을 반환
    if not valid_text(title) or priority not in VALID_PRIORITY:
        return failure("0012", "INVALID_INPUT")

    new_issue["id"] = next_id(data["issues"], "ISSUE")
    new_issue["project_id"] = project_id
    new_issue["title"] = title
    new_issue["status"] = "TODO"
    new_issue["priority"] = priority

    data["issues"].append(new_issue)

    save_data(data)

    return success(issue=new_issue)


def update_issue_status(issue_id: str, new_status: str) -> dict:
    """이슈 상태를 TODO에서 IN_PROGRESS, IN_PROGRESS에서 DONE으로 진행한다."""
    # TODO(Q3): 순방향 인접 전이인지 검증하고 해당 이슈만 변경한다.

    VALID_STATUSES = ["TODO", "IN_PROGRESS", "DONE"]

    data = load_data()

    issue = find(data["issues"], issue_id)

    # 이슈 ID가 없으면 NOT_FOUND 반환
    if issue is None:
        return failure("0021", "NOT_FOUND")

    # 정의되지 않은 상태 INVALID_INPUT 반환
    if new_status not in VALID_STATUSES:
        return failure("0022", "INVALID_INPUT")

    old_status = issue["status"]
    diff = VALID_STATUSES.index(new_status) - VALID_STATUSES.index(old_status)

    # 단계를 건너뛰거나 이전 상태로 돌아가면 INVALID_TRANSITION 반환
    if diff == 0:
        return success(issue_id=issue_id, old_status=old_status, new_status=new_status)
    if diff != 1:
        return failure("0023", "INVALID_TRANSITION")

    # 해당 이슈만 변경하고 저장
    issue["status"] = new_status
    save_data(data)

    return success(issue_id=issue_id, old_status=old_status, new_status=new_status)


DOMAIN_TOOLS = (list_issues, create_issue, update_issue_status)
