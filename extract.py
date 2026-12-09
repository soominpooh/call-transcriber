"""통화 내용에서 이름·상호·전화번호·주소를 찾아내는 규칙 기반 추출기 (오프라인).

AI 모델 없이 한국어 표현 패턴으로 찾기 때문에, 패턴에 맞지 않게 말한 정보는 놓칠 수 있다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# 전화번호
# --------------------------------------------------------------------------- #
_KO_DIGITS = {"공": "0", "영": "0", "빵": "0", "일": "1", "이": "2", "삼": "3", "사": "4",
              "오": "5", "육": "6", "륙": "6", "칠": "7", "팔": "8", "구": "9"}

_PHONE_RE = re.compile(
    r"(?<!\d)("
    r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}"          # 휴대폰
    r"|0(?:2|[3-6][1-5]|70|50\d?)[-.\s]?\d{3,4}[-.\s]?\d{4}"  # 지역번호·인터넷전화
    r"|1[5-9]\d{2}[-.\s]?\d{4}"                       # 1588-xxxx 등 대표번호
    r")(?!\d)"
)
# "공일공 사오육칠 팔구공일" 처럼 한글로 받아써진 번호
_KO_PHONE_RE = re.compile(r"[공영빵][공영빵일이삼사오육륙칠팔구\s\-,]{8,20}")


def _format_phone(digits: str) -> str:
    if digits.startswith("02"):
        return f"02-{digits[2:-4]}-{digits[-4:]}"
    if digits[0] == "1" and len(digits) == 8:
        return f"{digits[:4]}-{digits[4:]}"
    return f"{digits[:3]}-{digits[3:-4]}-{digits[-4:]}"


def find_phones(text: str) -> list[str]:
    out = []
    for m in _PHONE_RE.finditer(text):
        d = re.sub(r"\D", "", m.group(1))
        # '010 / 5214 / 5214-5809'처럼 가운데 자리를 되풀이해 말하면 앞뒤가 엉뚱하게 이어진다:
        # 잡힌 번호 바로 뒤에 '-네자리'가 붙어 있으면 마지막 묶음이 실제 가운데 자리다.
        tail = re.match(r"[-.](\d{4})(?!\d)", text[m.end():])
        last = re.search(r"(\d{3,4})$", m.group(1))
        if tail and last and re.search(r"\s\d{3,4}$", m.group(1)):
            d = re.match(r"\d{2,3}", d).group(0) + last.group(1) + tail.group(1)
        if 8 <= len(d) <= 11:
            out.append(_format_phone(d))
    for m in _KO_PHONE_RE.finditer(text):
        d = "".join(_KO_DIGITS.get(ch, "") for ch in m.group(0))
        # 뒤에 붙은 조사('이요'의 '이' 등)가 숫자로 읽혔을 수 있어 길이를 맞춰 본다
        for n in ((11, 10) if d.startswith("01") else (10, 9)):
            if len(d) >= n:
                out.append(_format_phone(d[:n]))
                break
    return out


# --------------------------------------------------------------------------- #
# 상호
# --------------------------------------------------------------------------- #
_BIZ_SUFFIX = (
    "공인중개사사무소|공인중개사|관리사무소|공판장|도매시장|기계|부동산|중개사무소|상사|물산|산업|건설|종합건설|전자|통신|은행|증권|보험|화재|생명|"
    "카드|캐피탈|저축은행|병원|의원|치과|한의원|약국|마트|백화점|센터|택배|운송|물류|익스프레스|식당|"
    "카페|학원|호텔|여행사|모터스|자동차|공업사|정비소|서비스|쇼핑|컴퍼니|그룹|솔루션|시스템|테크|"
    "엔지니어링|디자인|인테리어|세무사무소|세무회계|법무사|회계법인|법률사무소|법무법인|사무소|코리아|"
    "주식회사|유한회사|협회|조합|재단|공사|공단|청|시청|구청|군청|주민센터|우체국|경찰서|소방서|"
    "가구|전기|설비|광고|기획|미디어|출판|인쇄|약품|제약|식품|농산|수산|축산|유통|무역|상회|철물|"
    "스튜디오|클리닉|피부과|안과|이비인후과|내과|외과|정형외과|소아과|산부인과|동물병원|헤어|네일|"
    "PC방|모텔|펜션|리조트|골프|헬스|필라테스|태권도|어린이집|유치원|대학교|고등학교|중학교|초등학교"
)
_BIZ_RE = re.compile(rf"(?<![가-힣A-Za-z0-9])([가-힣A-Za-z0-9&]{{1,12}}?(?:{_BIZ_SUFFIX}))(?=[^가-힣]|[은는이가을를에의도와과랑요입이인고]|$)")
_CORP_RE = re.compile(r"(?:\(주\)|㈜|주식회사|유한회사)\s?([가-힣A-Za-z0-9&]{2,12})")
# 업종 앞에 오면 상호가 아닌 말 (예: '근처 부동산', '저희 센터')
_BIZ_STOP_PREFIX = {
    "근처", "저희", "우리", "그", "이", "저", "그쪽", "이쪽", "저쪽", "다른", "어느", "무슨", "고객", "콜",
    "동네", "옆", "앞", "뒤", "큰", "작은", "새", "가까운", "일반", "개인", "종합", "대형", "중고",
}
# 상호 뒤에 붙어 들어온 조사 ('레칸하고' → '레칸')
_PARTICLE_TAIL = re.compile(r"(?:하고|이고|이랑|랑|에서|으로|입니다|이에요|예요|이요|도|은|는|이|가|을|를|에|의|로|요)$")
_BIZ_STOP_WORDS = {"고객센터", "서비스", "센터", "시스템", "주식회사", "공사", "그룹", "청"}


def find_businesses(text: str) -> list[str]:
    out = []
    for m in _CORP_RE.finditer(text):
        name = _PARTICLE_TAIL.sub("", m.group(1))
        if len(name) >= 2:
            out.append(name)
    for m in _BIZ_RE.finditer(text):
        name = m.group(1)
        prefix = re.sub(rf"(?:{_BIZ_SUFFIX})$", "", name)
        if not prefix or prefix in _BIZ_STOP_PREFIX or name in _BIZ_STOP_WORDS:
            continue
        suffix = name[len(prefix):]
        if len(name) < 3 or (len(suffix) <= 2 and len(prefix) < 2):
            continue  # '소요가'처럼 짧은 말에 우연히 업종 글자가 붙은 경우
        out.append(name)
    return out


# --------------------------------------------------------------------------- #
# 이름
# --------------------------------------------------------------------------- #
_SURNAMES = set(
    "김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진지엄채원천"
    "방공현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용봉경"
)
_TITLES = ("과장|대리|부장|차장|팀장|실장|본부장|사장|부사장|전무|상무|이사|대표|원장|선생|교수|기사|"
           "주임|사원|매니저|소장|국장|회장|위원|작가|변호사|세무사|간호사|박사|고객|기자|목사|신부")
# 사람 이름 뒤에 오는 표현
_NAME_AFTER = re.compile(
    r"(?<![가-힣])([가-힣]{2,4})(?=\s?(?:입니다|이에요|예요|이고요|이구요|이라고 합니다|라고 합니다|"
    r"이라고 해요|라고 해요|씨|님))"
)
_NAME_BEFORE = re.compile(r"(?:성함은|이름은|저는|제 이름은|성함이)\s?([가-힣]{2,4}?)(?=[이]?(?:고|구|에|입|이|예|라|요|\s|$))")
_NAME_TITLE = re.compile(
    rf"(?<![가-힣])([가-힣]{{1,3}})\s?({_TITLES})"
    r"(?=님|께|에게|한테|입니|이에|이세|이시|이고|이구|은|는|이|가|도|요|\s|[.,?!]|$)"
)
_NOT_NAMES = {
    "감사", "확인", "예정", "고객", "죄송", "수고", "다음", "지금", "오늘", "내일", "어제", "이번", "저번",
    "다른", "그거", "이거", "저거", "여기", "거기", "주문", "번호", "도착", "문의", "정도", "부분", "전화",
    "사장", "대표", "선생", "기사", "본인", "다행", "정말", "진짜", "제가", "저희", "우리", "하나", "두개",
    "이름", "성함", "연락", "주소", "문자", "카톡", "메일", "가격", "금액", "차액", "계약", "결제", "입금",
    "안녕", "여보", "네네", "그럼", "이제", "아까", "나중", "보통", "혹시", "아마", "조금", "많이", "괜찮",
    "고생", "부탁", "알겠", "모르", "있습", "없습", "합니", "됩니", "입니", "세트", "비교", "마지막", "처음",
    "강남", "서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "제주", "경기", "강원",
}


def _plausible_name(s: str) -> bool:
    s = s.strip()
    if not (2 <= len(s) <= 4) or s[0] not in _SURNAMES:
        return False
    if s in _NOT_NAMES or s[:2] in _NOT_NAMES or s[:3] in _NOT_NAMES:
        return False
    if re.fullmatch(_TITLES, s) or all(ch in _KO_DIGITS for ch in s):
        return False
    if re.search(rf"(?:{_BIZ_SUFFIX})$", s):
        return False
    # 조사·어미로 끝나면 이름이 아닐 가능성이 높다
    if s[-1] in "은는을를에의도로과와요다서고":
        return False
    # '도매업', '공판장', '본사점' 같은 업종·장소 이름
    if len(s) == 3 and s[-1] in "업장점관청국팀실소":
        return False
    return True


def find_names(text: str) -> list[str]:
    out = []
    for m in _NAME_TITLE.finditer(text):
        person, title = m.group(1), m.group(2)
        if title == "고객":
            if _plausible_name(person):
                out.append(person)
            continue
        if len(person) == 1 and person in _SURNAMES:
            out.append(f"{person} {title}")
        elif _plausible_name(person):
            out.append(f"{person} {title}")
    for rx in (_NAME_AFTER, _NAME_BEFORE):
        for m in rx.finditer(text):
            n = m.group(1)
            # '박지영이고요' → '박지영이' 로 잡히면 끝의 '이' 제거
            if len(n) >= 4 and n.endswith("이"):
                n = n[:-1]
            # 호칭 없이 잡힌 이름은 3글자만 인정 ('공부', '석동', '선정하라' 같은 오검출 방지)
            if len(n) == 3 and _plausible_name(n):
                out.append(n)
    return out


# --------------------------------------------------------------------------- #
# 주소
# --------------------------------------------------------------------------- #
_REGION = ("서울특별시|서울시|서울|부산광역시|부산시|부산|대구광역시|대구시|대구|인천광역시|인천시|인천|"
           "광주광역시|광주시|광주|대전광역시|대전시|대전|울산광역시|울산시|울산|세종특별자치시|세종시|세종|"
           "경기도|경기|강원특별자치도|강원도|강원|충청북도|충북|충청남도|충남|전북특별자치도|전라북도|전북|"
           "전라남도|전남|경상북도|경북|경상남도|경남|제주특별자치도|제주도|제주")
_ADDR_TOKEN = (r"[가-힣][가-힣0-9]{0,9}(?:시|군|구|읍|면|동|리|로|길|\d가)(?=[\s\d]|$|[은는이가에의로을를요,])"
               r"(?:\s?\d{1,5}(?:-\d{1,4})?(?:번지|번길|번|길)?)?")
_BUILDING = r"(?:아파트|빌라|오피스텔|빌딩|타워|맨션|하우스|파크|팰리스|캐슬|자이|푸르지오|래미안|힐스테이트|더샵|프라자|상가|센터)"
_ADDR_RE = re.compile(
    rf"(?<![가-힣0-9])((?:(?:{_REGION})\s?)?(?:{_ADDR_TOKEN}\s?){{1,5}}"
    rf"(?:\d{{1,5}}(?:-\d{{1,4}})?(?:번지|호)?)?"
    rf"(?:(?:\s?[가-힣A-Za-z0-9]{{1,12}}){{0,2}}?{_BUILDING})?"
    rf"(?:\s?\d{{1,4}}동)?(?:\s?\d{{1,5}}호)?(?:\s?\d{{1,3}}층)?)"
)


_NOT_MYEON = re.compile(r"(?:니|러|하|되|보|다|라|으|시|려|렇|런|오|가|해|있|없|같|않|는|지|우|어|아)면$")


def find_addresses(text: str) -> list[str]:
    out = []
    for m in _ADDR_RE.finditer(text):
        a = m.group(1).strip()
        # 같은 말이 반복된 것('성죽길 성죽길 35', '78-1번지 78-1번지')은 한 번만
        toks = []
        for t in a.split():
            if not toks or toks[-1] != t:
                toks.append(t)
        a = " ".join(toks)
        rm = re.match(rf"(?:{_REGION})(?=\s|$)", a)
        has_region = rm is not None
        rest = a[rm.end():] if rm else a
        units = re.findall(r"[가-힣][가-힣0-9]+(?:시|군|구|읍|면|동|리|로|길)", rest)
        # '아니면', '그러면', '하시면' 같은 말은 '면'으로 끝나도 지명이 아니다
        if any(_NOT_MYEON.search(u) for u in units):
            continue
        has_num = re.search(r"\d", a) is not None
        has_road = re.search(r"[가-힣0-9](?:로|길)(?:\s|\d|$)", a) is not None
        # '강남역 근처', '이번 주' 같은 오검출을 막기 위해 조건을 건다
        if (has_region and len(units) >= 1) or (len(units) >= 2 and (has_num or has_region)) \
                or (has_road and has_num):
            a = re.sub(r"\s+", " ", a)
            a = re.sub(r"(?<=[번지호층동])\s?(?:로|으로|에|요|이요|예요)$", "", a)
            out.append(a)
    return out


# --------------------------------------------------------------------------- #
# 파일명 (갤럭시 통화 녹음: '통화 녹음 홍길동_231209_143015.m4a')
# --------------------------------------------------------------------------- #
# 공백 대신 '_'로 바뀐 이름('통화_녹음_홍길동_231209_143015')도 읽는다.
_GALAXY_RE = re.compile(r"^통화[\s_]*녹음[\s_]*(.+?)_(\d{6})_(\d{6})(?:\s*\(\d+\))?$")


def from_filename(stem: str) -> dict:
    m = _GALAXY_RE.match(stem.strip())
    if not m:
        return {}
    who, d, t = m.groups()
    who = who.replace("_", " ").strip()
    info = {"datetime": f"20{d[:2]}-{d[2:4]}-{d[4:]} {t[:2]}:{t[2:4]}:{t[4:]}"}
    digits = re.sub(r"\D", "", who)
    if who.lstrip().startswith("+82") and digits.startswith("82"):
        digits = "0" + digits[2:]   # 국제번호 표기(+82 10-…)
    if digits and len(digits) >= len(re.sub(r"[\s\-+]", "", who)) - 1:   # 숫자로만 된 이름 = 번호
        if 8 <= len(digits) <= 11 and (digits[0] == "0" or digits[0] == "1" and len(digits) == 8):
            info["phone"] = _format_phone(digits)
        else:
            # 앞에 다른 숫자가 붙은 번호(예: 77 + 01012345678)는 휴대폰 번호 부분만 읽는다
            # 휴대폰(010…) 또는 지역번호(02, 031~064 …) 일반전화
            m2 = (re.search(r"01[016789]\d{7,8}$", digits)
                  or re.match(r"^\d{1,3}?(0(?:2\d{7,8}|[3-6][1-5]\d{7,8}|70\d{8}))$", digits))
            info["phone"] = _format_phone(m2.group(m2.lastindex or 0)) if m2 else digits
    else:
        info["contact"] = who
    return info


# --------------------------------------------------------------------------- #
@dataclass
class Info:
    names: list[str] = field(default_factory=list)
    businesses: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    addresses: list[str] = field(default_factory=list)
    contact: str = ""        # 파일명에 저장된 연락처 이름
    caller_phone: str = ""   # 파일명에 있는 상대방 번호(연락처에 없는 사람)
    datetime: str = ""       # 파일명에 있는 통화 일시

    def empty(self) -> bool:
        return not (self.names or self.businesses or self.phones or self.addresses
                    or self.contact or self.caller_phone)


def _drop_contained(items: list[str], limit: int = 0) -> list[str]:
    """다른 결과에 통째로 들어 있는 짧은 결과는 뺀다 ('복지협회' ⊂ '한국근로복지협회')."""
    keys = [x.replace(" ", "") for x in items]
    out = [x for x, k in zip(items, keys)
           if not any(k != o and k in o for o in keys)]
    return out[:limit] if limit else out


def _uniq(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        k = x.replace(" ", "")
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def extract(text: str, file_stem: str = "") -> Info:
    info = Info(
        names=find_names(text),
        businesses=find_businesses(text),
        phones=find_phones(text),
        addresses=find_addresses(text),
    )
    f = from_filename(file_stem) if file_stem else {}
    info.caller_phone = f.get("phone", "")
    info.contact = f.get("contact", "")
    info.datetime = f.get("datetime", "")
    # 상호로 잡힌 말은 이름에서 뺀다
    biz = {b.replace(" ", "") for b in info.businesses}
    info.names = [n for n in info.names if n.replace(" ", "") not in biz]
    info.names = _uniq(info.names)
    info.businesses = _drop_contained(_uniq(info.businesses))
    info.phones = [p for p in _uniq(info.phones) if p != info.caller_phone]
    info.addresses = _drop_contained(_uniq(info.addresses), limit=3)
    return info


def render_info(info: Info) -> list[str]:
    def row(label: str, items: list[str]) -> str:
        return f"{label}: " + (", ".join(items) if items else "-")

    out = ["[주요 정보]"]
    if info.contact:
        out.append(f"통화 상대: {info.contact} (연락처에 저장된 이름)")
    if info.caller_phone:
        out.append(f"통화 상대 번호: {info.caller_phone}")
    if info.datetime:
        out.append(f"통화 일시: {info.datetime}")
    out += [
        row("이름", info.names),
        row("상호", info.businesses),
        row("전화번호(대화 중)" if info.caller_phone else "전화번호", info.phones),
        row("주소", info.addresses),
        "※ 통화 내용에서 자동으로 찾은 것이라 틀리거나 빠진 것이 있을 수 있습니다.",
        "-" * 40,
    ]
    return out
