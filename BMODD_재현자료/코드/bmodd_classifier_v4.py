"""BMODD paper-definition classifier v4 for Korean business reports."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
import re
from typing import Any, Dict, List, NamedTuple

EXCLUDE = "Exclude"

# Original sentence preprocessing

DIGITAL_CORE_TERMS = [
    "디지털 전환",
    "디지털전환",
    "디지털 전략",
    "디지털 혁신",
    "디지털화",
    "디지타이제이션",
    "디지털 트랜스포메이션",
    "인공지능",
    "머신러닝",
    "딥러닝",
    "생성형 ai",
    "생성 ai",
    "ai",
    "빅데이터",
    "데이터 분석",
    "데이터 플랫폼",
    "데이터 기반",
    "클라우드",
    "사물인터넷",
    "iot",
    "블록체인",
    "사이버보안",
    "사이버 보안",
    "정보보안",
    "rpa",
    "로봇 프로세스 자동화",
    "스마트팩토리",
    "스마트 팩토리",
    "스마트공장",
    "스마트 공장",
    "지능형 공장",
    "스마트 제조",
    "디지털 트윈",
    "5g",
    "디지털 플랫폼",
    "디지털 서비스",
    "디지털 솔루션",
    "디지털 시대",
    "4차 산업혁명",
    "온라인 채널",
    "디지털 채널",
    "전자상거래",
    "이커머스",
    "e-commerce",
    "ecommerce",
    "모바일 앱",
    "모바일 플랫폼",
    "앱 서비스",
    "커넥티드카",
    "커넥티드 카",
    "커넥티드 서비스",
    "스마트 모빌리티",
    "모빌리티 서비스",
    "스마트홈",
    "스마트 홈",
    "erp",
    "mes",
    "scm",
    "crm",
]

TABLE_NOISE_PATTERNS = [
    r"^\(?단위\s*:",
    r"^\(?주\s*:",
    r"^구\s*분\s",
    r"^구분\s",
    r"^목\s*차$",
    r"^해당사항\s*없음",
    r"^감사의견",
    r"^연결재무제표",
    r"^재무제표",
    r"^주석",
    r"^자본금\s*변동사항",
    r"^주식의\s*총수",
    r"^임원\s*및\s*직원",
    r"^이사회",
    r"^감사위원회",
    r"^타법인\s*출자",
    r"^특수관계자",
    r"^파생상품",
    r"^공정가치",
    r"^범주별\s*금융상품",
    r"^당기\s+전기",
    r"국내외\s*주요기업",
    r"서울특별시|경기도|부산광역시|대구광역시|인천광역시|대한민국",
    r"지급보증|우발부채|보증보험|공탁보증|이행\(지급\)|이행\(계약\)|이행\(하자\)",
    r"재원\s*조달방법",
    r"소요자금\s*미정",
    r"사업자등록번호|법인등록번호",
    r"대표자명|소재지|설립일",
]

HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")

LATIN_RE = re.compile(r"[A-Za-z]")

KOREAN_TOKEN_RE = re.compile(r"[\uac00-\ud7a3A-Za-z0-9&+-]+")

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+")

KOREAN_END_RE = re.compile(r"(다|니다|한다|된다|하였다|했다|있다|없다|이다|임|함|됨|음)[.!?]?$")

def compile_terms(terms: Sequence[str]) -> Dict[str, re.Pattern[str]]:
    patterns: Dict[str, re.Pattern[str]] = {}
    for term in terms:
        escaped = re.escape(term).replace(r"\ ", r"\s*")
        if re.fullmatch(r"[A-Za-z0-9&.+-]+", term):
            pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        else:
            pattern = escaped
        patterns[term] = re.compile(pattern, flags=re.IGNORECASE)
    return patterns

DIGITAL_CORE_PATTERNS = compile_terms(DIGITAL_CORE_TERMS)

TABLE_NOISE_REGEX = [re.compile(pattern, flags=re.IGNORECASE) for pattern in TABLE_NOISE_PATTERNS]

def normalize_text(text: str) -> str:
    text = html.unescape(text or "")
    text = text.replace("&cr;", "\n").replace("&#13;", "\n")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()

def clean_segment(segment: str) -> str:
    segment = normalize_text(segment)
    segment = re.sub(r"[◆◇●■□▶▷※]+", " ", segment)
    segment = re.sub(r"\s+", " ", segment)
    return segment.strip(" \t\r\n-;:·ㆍ")

def match_terms(text: str, patterns: Dict[str, re.Pattern[str]]) -> List[str]:
    return [term for term, pattern in patterns.items() if pattern.search(text)]

def is_table_noise(segment: str) -> bool:
    if any(pattern.search(segment) for pattern in TABLE_NOISE_REGEX):
        return True
    if "-----------" in segment or "========" in segment:
        return True
    if segment.count("|") >= 2 or segment.count("\t") >= 2:
        return True
    digit_count = len(re.findall(r"\d", segment))
    if len(segment) and digit_count / len(segment) > 0.35:
        return True
    comma_count = segment.count(",")
    tokens = KOREAN_TOKEN_RE.findall(segment)
    if tokens and comma_count / len(tokens) > 0.35:
        return True
    if len(tokens) >= 8:
        numeric_tokens = [token for token in tokens if re.fullmatch(r"[\d,./()%+-]+", token)]
        if len(numeric_tokens) / len(tokens) > 0.35:
            return True
    return False

def is_korean_narrative_segment(segment: str) -> bool:
    if len(segment) < 25 or len(segment) > 700:
        return False
    hangul_chars = len(HANGUL_RE.findall(segment))
    if hangul_chars < 15:
        return False
    tokens = KOREAN_TOKEN_RE.findall(segment)
    if len(tokens) < 5:
        return False
    if is_table_noise(segment):
        return False
    return True

def split_korean_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    text = re.sub(r"[•]+", "\n", text)
    raw_lines = [clean_segment(line) for line in text.splitlines()]
    raw_lines = [line for line in raw_lines if line]

    candidates: List[str] = []
    buffer: List[str] = []

    def flush_buffer() -> None:
        if not buffer:
            return
        combined = clean_segment(" ".join(buffer))
        buffer.clear()
        if not combined:
            return
        parts = SENTENCE_SPLIT_RE.split(combined)
        for part in parts:
            cleaned = clean_segment(part)
            if is_korean_narrative_segment(cleaned):
                candidates.append(cleaned)

    for line in raw_lines:
        if is_table_noise(line) and not match_terms(line, DIGITAL_CORE_PATTERNS):
            flush_buffer()
            continue
        buffer.append(line)
        current = clean_segment(" ".join(buffer))
        if KOREAN_END_RE.search(line) or len(current) >= 350:
            flush_buffer()
    flush_buffer()

    return candidates

# Frozen baseline classifier

def rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, flags=re.IGNORECASE)

ACCOUNTING_RE = rx(
    r"무형자산|상각(?:누계액|비|이|을)|장부금액|역사적\s*원가|내용연수|"
    r"재무제표|회계정책|손상차손|공정가치|이연법인세|주석\s*\d|"
    r"차입금명칭|전자단기사채|출자약정금액|리스채권|특수관계자.{0,80}거래|"
    r"수익인식|자본화된\s*개발비|컴퓨터소프트웨어|"
    r"\([12]\)\s*(?:제품|상품|재화)의\s*판매\s*(?:연결)?회사는|"
    r"영업이익\s*감소.{0,100}대손충당금|구\s*분.{0,120}영업이익|"
    r"산출기준.{0,100}(?:단가|가격변동)|주요\s*가격변동요인|가격변동추이|"
    r"유형자산\s*취득약정|관계기업.{0,120}ERP\s*구축\s*컨설팅"
)

ENTITY_OR_NAME_RE = rx(
    r"투자조합|벤처투자조합|사모투자|스마트신세계|스마트\s*CKD|"
    r"나이스비즈니스플랫폼|요즈마글로벌AI펀드|메디클라우드.{0,40}전환사채|"
    r"스마트사이드주식회사|스마트로더\s*전자단기사채|스마트역삼"
)

NON_DIGITAL_COLLISION_RE = rx(
    r"당사\s*맥주인\s*['\"]?클라우드|클라우드\s*제품\s*리뉴얼|"
    r"브랜드\s*플랫폼|CPU\s*플랫폼|터빈.{0,20}플랫폼|날개\s*구조물\s*플랫폼|"
    r"마우스\s*플랫폼|항체.{0,30}플랫폼|기술\s*플랫폼으로\s*폴리|"
    r"신약개발\s*플랫폼(?!.*AI)|화학적으로\s*현실화시켜.{0,30}플랫폼|"
    r"모바일\s*화면.{0,30}레진|모바일\s*스마트기기\s*시장.{0,30}소재|"
    r"AI\s*실린더\s*헤드|PBV.{0,60}플랫폼|플랫폼.{0,60}PBV|"
    r"사외이사.{0,180}4차\s*산업혁명|4차\s*산업혁명.{0,180}사외이사"
)

FINANCIAL_ENTITY_RE = rx(
    r"(?:AI|디지털|플랫폼).{0,25}(?:펀드|투자조합).{0,100}"
    r"(?:청산|지분증권|금융자산|처분손실|특수관계자\s*거래)"
)

NEGATION_RE = rx(r"미영위|추진을\s*중단|영위하지\s*않|사업을\s*영위하지|미추진")

BUSINESS_PURPOSE_RE = rx(
    r"사업\s*목적|목적\s*사업|정관에\s*기재된|목\s*적\s*사\s*업|"
    r"사업\s*분야\(업종|변경\s*후\s*사업목적|각호에\s*관련된|"
    r"진출\s*목적|사업분야\s*및\s*진출목적"
)

BUSINESS_LIST_RE = rx(
    r"제조\s*및\s*판매업|개발\s*및\s*판매업|소프트웨어\s*개발업|"
    r"전자상거래업|통신판매업|온라인\s*판매업|정보서비스업|"
    r"판매조직.{0,160}스마트팜사업부문|사업부문\s*주요\s*매출품목|"
    r"(?:개발|판매)사업/?제품\s*판매사업|판매업\s*\d+\.?$|"
    r"물류업\s*엔터테인먼트.{0,120}미디어플랫폼\s*사업|"
    r"전자상거래를\s*통한\s*상품\s*용역의\s*판매|"
    r"사업부문\s*요약\s*재무현황|사업부.{0,80}(?:소프트웨어|시스템)|"
    r"시스템소프트(?:웨어)?개발.{0,100}(?:사업부|수출|제품)"
)

SCOPE_ENUM_RE = rx(
    r"영위하고\s*있는\s*사업|사업부문\s*주요\s*매출품목|"
    r"시스템\s*소프트웨어\s*개발\s*및\s*공급업|"
    r"소프트웨어\s*(?:연구)?개발\s*및\s*(?:판매|공급)업?|"
    r"응용소프트웨어\s*개발\s*및\s*공급업|"
    r"소프트웨어\s*개발\s*및\s*판매\s*\(주\)|"
    r"소프트웨어.{0,50}연결조정.{0,30}영업이익"
)

CHRONOLOGY_RE = rx(
    r"(?:회사\s*)?연혁|(?:19|20)\d{2}\.\d{1,2}.{0,180}(?:19|20)\d{2}\.\d{1,2}|"
    r"(?:19|20)\d{2}년\s*\d{1,2}월.{0,180}(?:19|20)\d{2}년\s*\d{1,2}월|"
    r"경영상의\s*주요계약.{0,240}(?:도입계약|전산용역)"
)

BOARD_LIST_RE = rx(r"보고사항|의안내용|가결\s*찬성|이사회.{0,40}(?:결의|승인)")

GENERIC_CONTEXT_RE = rx(
    r"산업의\s*(?:현황|정의|개요|특성|성장성)|시장의\s*향후\s*전망|성장할\s*것으로\s*예상|"
    r"수요가?\s*(?:증가|확대)|시장(?:의\s*특성|\s*특성)|"
    r"시장(?:은|이|의)?.{0,50}(?:성장|확대|전망|전환|증가)|"
    r"산업(?:은|이|의)?.{0,50}(?:성장|확대|전망|변화|전환)|"
    r"정부(?:는|가|의|에서|\s*또한)|국가적\s*차원|우리\s*기업들도|"
    r"모든\s*기업|대기업들도|업체들이|글로벌\s*(?:기업|브랜드)들은|"
    r"업계는|최근\s*원양어업은|네덜란드의\s*시스템|"
    r"제작사들은|플랫폼\s*사는|유통\s*환경의\s*변화|활성화되고\s*있|"
    r"증가하고\s*있는\s*상황|경쟁이\s*심화되고|디지털\s*TV는|"
    r"참고자료\s*:|지속적인\s*관심이\s*필요|주목을\s*받고\s*있는|"
    r"발생하고\s*있는\s*추세|공급과\s*수요.{0,40}성장|"
    r"판매경로\s*및\s*판매방법|판매조직.{0,60}온라인담당|"
    r"급속히\s*확대되는\s*추세|산업.{0,70}방향이\s*새롭게\s*떠오르|"
    r"향후.{0,60}추이.{0,30}전망|경쟁\s*환경.{0,80}중요성|"
    r"중요한\s*성공요인|진화에\s*따라.{0,60}변화|"
    r"성장에\s*따라.{0,100}(?:급증|적용.{0,20}확대)|"
    r"브랜드들.{0,120}큰\s*관심"
)

FOCAL_FIRM_RE = rx(r"당사|우리\s*회사|회사(?:는|가|의)|연결회사|연결실체|그룹(?:은|내)")

EXPLICIT_FOCAL_RE = rx(
    r"당사|우리\s*회사|연결회사|연결실체|그룹(?:은|내)|"
    r"회사(?:는|가)\s*(?:새로운|디지털|스마트|온라인|데이터)"
)

EXTERNAL_COMPANY_RE = rx(
    r"마이크로소프트|구글|아마존|알리바바|테슬라|인텔|"
    r"(?<![A-Za-z])Intel(?![A-Za-z])|(?<![A-Za-z])AMD(?![A-Za-z])|"
    r"메리바라|\bGM\b|General\s*Motors|해외\s*경쟁사|경쟁업체들은"
)

FOURTH_IR_RE = rx(r"4차\s*산업혁명|제4차\s*산업혁명|디지털\s*시대")

STRONG_DIGITAL_RE = rx(
    r"디지털(?:화|\s*(?:전환|트랜스포메이션|혁신|전략|플랫폼|서비스|솔루션|Amp))|"
    r"인공지능|생성형?\s*AI|(?<![A-Za-z])AI(?![A-Za-z])|머신러닝|딥러닝|"
    r"빅데이터|데이터\s*(?:분석|플랫폼|기반)|클라우드\s*(?:서비스|컴퓨팅|플랫폼)|"
    r"사물인터넷|(?<![A-Za-z])IoT(?![A-Za-z])|블록체인|디지털\s*트윈|"
    r"스마트\s*(?:팩토리|공장|제조|생태공장|상수도)|지능형.{0,25}시스템|"
    r"(?<![A-Za-z])RPA(?![A-Za-z])|로봇(?:\s*프로세스\s*자동화|\s*기술|\s*시스템|\s*개발)|"
    r"사이버\s*보안|정보보안|(?<![A-Za-z])(?:ERP|MES|WMS|TMS|CRM|BIM)(?![A-Za-z])|"
    r"자율주행|알고리즘|데이터베이스|5G|Bluetooth|UWB|3D\s*스캔|드론|"
    r"(?<![A-Za-z])TES(?![A-Za-z])|"
    r"구독경제.{0,30}결제|휴대폰\s*결제|커넥티드카"
)

ONLINE_DIGITAL_RE = rx(
    r"온라인\s*(?:채널|판매|쇼핑몰|몰|사업|플랫폼|마케팅|부문)|"
    r"전자상거래|이커머스|e-?커머스|모바일\s*(?:앱|플랫폼|서비스|사이트|경로)|"
    r"디지털\s*채널|옴니\s*채널|비대면\s*(?:서비스|채널)|(?<![A-Za-z])OTT(?![A-Za-z])|"
    r"온라인.{0,45}(?:판매|매출|수익|채널|사업|몰|마케팅|진출|입점|확대)|"
    r"모바일.{0,35}(?:서비스|플랫폼|판매|결제|개발|운영)|"
    r"온라인으로\s*연계|온라인을\s*근간|인터넷\s*온라인\s*광고"
)

AUTOMATION_RE = rx(
    r"설비\s*자동화|설비자동화|자동화\s*(?:설비|시설|라인|시스템|공정|기술|투자)|"
    r"자동화를\s*(?:지속|추진|적용)|자동화(?:의|에)?\s*(?:지속적인\s*)?투자|"
    r"자동화\s*(?:신기술|솔루션)|자동화(?:하|했|하여|되|된)|"
    r"설비를?\s*자동화|로봇을?\s*(?:활용|적용)|공정\s*자동화|"
    r"설계\s*자동화|무인\s*자동화|로봇\s*시스템|서비스\s*로봇|"
    r"스마트\s*(?:팜|홈|시티|가구)|원격\s*(?:측정|검침|모니터링)"
)

PLATFORM_RE = rx(r"플랫폼")

SOFTWARE_RE = rx(r"소프트웨어|IT\s*(?:서비스|시스템|솔루션)|정보시스템")

DATA_OPERATION_RE = rx(
    r"데이터.{0,35}(?:수집|적재|집적|축적|분석|활용|관리|통합|연결|검증)|"
    r"(?:수집|적재|집적|축적|분석|활용|관리|통합).{0,35}데이터"
)

ACTION_RE = rx(
    r"구축|도입|개발|투자|적용|활용|운영|추진|확대|고도화|개선|최적화|"
    r"자동화|통합|출시|제공|강화|협력|제휴|상용화|인수|취득|설립|체결|"
    r"전환|개편|확보|발굴|공급|판매|론칭|오픈|신설|충원|참여|"
    r"수집|적재|집적|축적|측정|관리|조회|모니터링|자리매김|매출이\s*발생|"
    r"성장하였습니다|증가하고\s*있|집중|도모|시행|진행|기획|제작|보급|"
    r"소개|중개|발생|자리매김|서비스를\s*제공"
)

IMPLEMENTED_RE = rx(
    r"구축(?:하|했|하여|되어|중)|도입(?:하|했|하여|되어|중)|"
    r"개발(?:하|했|하여|완료|중)|운영(?:하|했|하여|중)|출시|론칭|오픈|"
    r"인수|취득|설립|투자(?:하|했|하여|중)|체결|적용(?:하|했|하여|중)|"
    r"활용(?:하|했|하여|중)|제공(?:하|했|하여|중)|판매(?:하|했|하여|중)|"
    r"확대(?:하|했|하여|중)|강화(?:하|했|하여|중)|고도화(?:하|했|하여|중)|"
    r"진출|전환(?:하|했|하여|중)|시행|수취하였습니다|운용"
)

PLAN_RE = rx(r"계획|예정|목표|추구|하고자|하겠습니다|추진\s*중|준비\s*중|검토")

GENERIC_HYPE_RE = rx(
    r"4차\s*산업혁명|제4차\s*산업혁명|디지털\s*시대|선제적으로\s*대응|"
    r"적극적으로\s*대응|발맞춰|총력을\s*다하|노력하겠습니다|메가트렌드"
)

VAGUE_FIRM_CLAIM_RE = rx(
    r"디지털\s*플랫폼\s*서비스\s*차별화로.{0,80}시너지|"
    r"수준\s*높은\s*솔루션을\s*제공하고.{0,100}수익을\s*확보|"
    r"미래먹거리를\s*선점.{0,80}총력을\s*다하|"
    r"유망분야.{0,80}신규사업을\s*적극\s*발굴|"
    r"유통구조\s*변화에\s*대처하여.{0,80}성장세|"
    r"다양한\s*플랫폼과\s*협업.{0,120}기업으로\s*거듭|"
    r"온라인\s*수익성\s*강화.{0,100}외형\s*성장"
)

BMI_RE = rx(
    r"비즈니스\s*모델|사업\s*모델|수익\s*모델|구독|정기구독|반복\s*매출|"
    r"고객\s*(?:경험|편의|가치)|온라인\s*(?:채널|판매|쇼핑몰|몰|사업)|"
    r"전자상거래|이커머스|e-?커머스|모바일\s*(?:앱|플랫폼|서비스|사이트)|"
    r"디지털\s*(?:플랫폼|서비스|솔루션|채널)|플랫폼\s*(?:사업|서비스)|"
    r"솔루션\s*(?:사업|서비스|제공|공급|개발)|신규\s*서비스|"
    r"모빌리티\s*서비스|커넥티드|핀테크|전자결제|간편결제|D2C|O2O|"
    r"스마트\s*(?:제품|홈|팜)|온라인과\s*오프라인|온/?오프라인|옴니|"
    r"CRM|맞춤형\s*마케팅|데이터.{0,30}고객|고객.{0,30}데이터|"
    r"온라인\s*부문|온라인\s*비즈니스|온라인몰|웹사이트|모바일\s*사이트|"
    r"IT\s*서비스|ERP\s*솔루션|소프트웨어\s*(?:개발|서비스)|"
    r"스마트.{0,30}솔루션|비즈니스\s*플랫폼|덴탈\s*비타민"
)

DIRECT_BMI_RE = rx(
    r"비즈니스\s*모델|사업\s*모델|수익\s*모델|구독|정기구독|"
    r"온라인.{0,45}(?:채널|판매|쇼핑몰|몰|사업|비즈니스|마케팅|입점|진출|매출|수익)|"
    r"전자상거래|이커머스|e-?커머스|모바일.{0,35}(?:서비스|플랫폼|사이트|결제)|"
    r"디지털\s*(?:플랫폼|서비스|솔루션|채널)|CRM|맞춤형\s*마케팅|"
    r"(?:고객.{0,35}데이터|데이터.{0,35}고객)|핀테크|전자결제|간편결제|휴대폰\s*결제|"
    r"IT\s*서비스|ERP\s*솔루션|소프트웨어\s*(?:서비스|판매)|"
    r"플랫폼.{0,45}(?:사업|서비스|고객|매출|수익|판매|거래|취득|인수)|"
    r"(?:사업|서비스|고객|매출|수익|판매|거래|취득|인수).{0,45}플랫폼|"
    r"스마트.{0,35}솔루션|자동화\s*솔루션|온라인과\s*오프라인|온/?오프라인|"
    r"D2C|O2O|덴탈\s*비타민"
)

SMART_PRODUCT_RE = rx(
    r"IoT.{0,45}(?:제품|서비스|기기)|(?:제품|서비스|기기).{0,45}IoT|"
    r"자율주행.{0,35}(?:개발|솔루션|제품)|로봇.{0,35}(?:개발|솔루션|서비스)|"
    r"AI.{0,35}(?:제품|서비스|비즈니스\s*모델)|"
    r"(?:제품|서비스|비즈니스\s*모델).{0,35}AI"
)

CUSTOMER_OR_REVENUE_RE = rx(
    r"고객|판매|매출|수익|채널|서비스|사업|거래|결제|마케팅|유통|시장\s*진출"
)

CURRENT_LANGUAGE_RE = rx(
    r"현재|지속|운영\s*중|진행\s*중|추진\s*중|확대\s*중|\d{4}\s*~|"
    r"이후|그동안|강화한\s*결과|진출한\s*결과"
)

PLATFORM_QUALIFIER_RE = rx(
    r"디지털|온라인|모바일|데이터|AI|인공지능|블록체인|소프트웨어|전자상거래|"
    r"이커머스|결제|핀테크|물류|헬스케어|미래농업|OTT|NDC|고객|비즈니스|"
    r"수익|거래|대출비교|콘텐츠|덴탈|유통|판매|채널|사업|기록관리|동영상"
)

ACCOUNTING_EXCEPTION_RE = rx(
    r"당기\s*중.{0,180}(?:자동화\s*설비|디지털\s*플랫폼|WMS).{0,120}(?:백만원|대체)|"
    r"ERP\s*구축\s*컨설팅.{0,100}(?:개발약정|계약)"
)

PERSONNEL_BIO_RE = rx(
    r"미등기\s*임원|미등기\s*상근|주요\s*경력.{0,120}(?:이커머스|AI)|글로벌이커머스\s*상무"
)

SOFTWARE_SPECIFIC_RE = rx(r"서비스|솔루션|시스템|개발|운영|공급|판매|구축|사업")

ACTIVE_OPERATION_RE = rx(
    r"영위하고\s*있|운영하고\s*있|판매를\s*시작|매출이\s*발생|매출을\s*달성|"
    r"서비스를\s*제공|사업부문은|온라인을\s*근간|판매하고\s*있|자리매김|"
    r"운영중|핵심\s*사업부문으로\s*성장|온라인몰.{0,40}매출"
)

NAMED_COMPANY_RE = rx(r"\(주\)|㈜|주식회사")

ATTRIBUTION_RE = rx(r"연구개발\s*실적|개발기술|정부보조금을\s*수취|특허명|연구과제")

OWNED_STRATEGY_RE = rx(r"전략을\s*추진|중점\s*추진")

FOCAL_GENERIC_ACTION_RE = rx(r"강화에\s*집중|개선을\s*도모|개발하여|구축하여")

BOARD_ACTION_RE = rx(r"계약을\s*체결|투자|인수|취득")

CONCRETE_INTENT_RE = rx(r"진출\s*목적|하고자|위하여|판매\s*채널\s*확대")

BUSINESS_IMPLEMENTATION_RE = rx(
    r"영위\s*중|운영\s*중|매출이?\s*(?:발생|달성)|매출을\s*달성|"
    r"판매를\s*시작|론칭|보급하고\s*있|합작법인을\s*설립|투자\s*하는\s*약정|"
    r"당사.{0,100}플랫폼을?\s*통(?:해|하여).{0,140}(?:중개|제공|판매)"
)

INTENT_ADD_RE = rx(r"(?:개발|운영|판매)\s*추가\s*$")

PLATFORM_VALUE_RE = rx(r"서비스|사업|고객|판매|매출|수익|거래|제공|공급")

STATIC_EQUIPMENT_RE = rx(r"자동화\s*설비를?\s*갖추(?:고|어|었)")

EQUIPMENT_LIST_RE = rx(
    r"(?:공장|물류).{0,20}자동화\s*설비\s*등|"
    r"자동화\s*설비\s*등\s*(?:\(주\)|㈜|$)"
)

AUTOMATION_CHANGE_RE = rx(r"자동화.{0,60}(?:투자|확대|구축|도입|증설|신설|전환|개선)")

def stale_historical(sentence: str, report_year: int | None) -> bool:
    if not report_year:
        return False
    years = [int(value) for value in re.findall(r"(?:19|20)\d{2}", sentence)]
    if not years:
        return False
    current_language = CURRENT_LANGUAGE_RE.search(sentence)
    return max(years) <= report_year - 2 and not current_language

def stale_chronology(sentence: str, report_year: int | None) -> bool:
    if not CHRONOLOGY_RE.search(sentence):
        return False
    years = [int(value) for value in re.findall(r"(?:19|20)\d{2}", sentence)]
    if not years:
        return True
    if not report_year:
        return False
    return max(years) < report_year

def platform_is_digital(sentence: str) -> bool:
    if not PLATFORM_RE.search(sentence) or NON_DIGITAL_COLLISION_RE.search(sentence):
        return False
    return bool(PLATFORM_QUALIFIER_RE.search(sentence))

def normalized_company_tokens(corp_name: str | None) -> list[str]:
    if not corp_name:
        return []
    cleaned = re.sub(r"[()（）㈜주식회사\s]", "", str(corp_name))
    tokens = [cleaned]
    if cleaned.endswith("홀딩스"):
        tokens.append(cleaned.removesuffix("홀딩스"))
    return [token for token in tokens if len(token) >= 2]

def classify_sentence_v2(
    sentence: str,
    report_year: int | None = None,
    corp_name: str | None = None,
) -> Dict[str, Any]:
    sentence = " ".join(str(sentence).split())
    accounting = bool(ACCOUNTING_RE.search(sentence))
    entity_name = bool(ENTITY_OR_NAME_RE.search(sentence))
    collision = bool(NON_DIGITAL_COLLISION_RE.search(sentence))
    financial_entity = bool(FINANCIAL_ENTITY_RE.search(sentence))
    negated = bool(NEGATION_RE.search(sentence))
    business_purpose = bool(BUSINESS_PURPOSE_RE.search(sentence))
    board_list = bool(BOARD_LIST_RE.search(sentence))
    generic_context = bool(GENERIC_CONTEXT_RE.search(sentence))
    company_tokens = normalized_company_tokens(corp_name)
    focal_name_present = any(token in re.sub(r"\s+", "", sentence) for token in company_tokens)
    focal_firm = bool(FOCAL_FIRM_RE.search(sentence) or focal_name_present)
    explicit_focal_language = bool(EXPLICIT_FOCAL_RE.search(sentence))
    explicit_focal = bool(explicit_focal_language or focal_name_present)
    external_company_context = bool(EXTERNAL_COMPANY_RE.search(sentence) and not explicit_focal)

    strong_digital = bool(STRONG_DIGITAL_RE.search(sentence))
    online_digital = bool(ONLINE_DIGITAL_RE.search(sentence))
    automation = bool(AUTOMATION_RE.search(sentence))
    data_operation = bool(DATA_OPERATION_RE.search(sentence))
    platform_digital = platform_is_digital(sentence)
    software = bool(SOFTWARE_RE.search(sentence))
    fourth_ir = bool(FOURTH_IR_RE.search(sentence))

    accounting_exception = bool(ACCOUNTING_EXCEPTION_RE.search(sentence))
    name_only = entity_name and not (IMPLEMENTED_RE.search(sentence) and not accounting)
    personnel_bio = bool(PERSONNEL_BIO_RE.search(sentence))
    hard_non_digital = (
        (accounting and not accounting_exception)
        or collision
        or financial_entity
        or negated
        or name_only
        or personnel_bio
    )
    technology_specific = strong_digital or online_digital or automation or data_operation or platform_digital
    software_specific = software and bool(SOFTWARE_SPECIFIC_RE.search(sentence))
    digital_relevance = technology_specific or software_specific or fourth_ir
    strategy_relevance = technology_specific or software_specific
    if hard_non_digital:
        digital_relevance = False
        strategy_relevance = False

    action = bool(ACTION_RE.search(sentence))
    implemented = bool(IMPLEMENTED_RE.search(sentence))
    stale = stale_historical(sentence, report_year) or stale_chronology(sentence, report_year)
    static_equipment_description = bool(
        STATIC_EQUIPMENT_RE.search(sentence) and not AUTOMATION_CHANGE_RE.search(sentence)
    )
    active_operation = bool(ACTIVE_OPERATION_RE.search(sentence))
    action = bool(action or implemented or active_operation)
    implemented = bool(implemented or active_operation)
    list_like_scope = bool(
        (BUSINESS_LIST_RE.search(sentence) and not active_operation)
        or SCOPE_ENUM_RE.search(sentence)
    )

    named_company = bool(NAMED_COMPANY_RE.search(sentence))
    attributable = (
        focal_firm
        or named_company
        or implemented
        or bool(ATTRIBUTION_RE.search(sentence))
        or bool(OWNED_STRATEGY_RE.search(sentence))
        or (action and not generic_context)
    )
    if generic_context and not (
        explicit_focal_language
        or OWNED_STRATEGY_RE.search(sentence)
        or (
            focal_name_present
            and (
                implemented
                or FOCAL_GENERIC_ACTION_RE.search(sentence)
            )
        )
    ):
        attributable = False

    # Fourth-industrial-revolution rhetoric is disclosure, not evidence of a
    # digital strategy unless a concrete technology or software is also named.
    substantive = bool(strategy_relevance and action and attributable)
    if stale or list_like_scope:
        substantive = False
    if static_equipment_description or EQUIPMENT_LIST_RE.search(sentence):
        substantive = False
    if external_company_context:
        substantive = False
    if business_purpose and not BUSINESS_IMPLEMENTATION_RE.search(sentence):
        substantive = False
    if INTENT_ADD_RE.search(sentence):
        substantive = False
    if board_list and not BOARD_ACTION_RE.search(sentence):
        substantive = False
    if VAGUE_FIRM_CLAIM_RE.search(sentence):
        substantive = False

    # A specific implementation plan counts as strategy; a charter-only intention does not.
    specific_plan = bool(
        strategy_relevance
        and PLAN_RE.search(sentence)
        and focal_firm
        and IMPLEMENTED_RE.search(sentence)
        and not business_purpose
        and not generic_context
        and not hard_non_digital
        and not VAGUE_FIRM_CLAIM_RE.search(sentence)
    )
    if specific_plan and not stale:
        substantive = True

    bmi = bool(
        substantive
        and (
            DIRECT_BMI_RE.search(sentence)
            or
            (BMI_RE.search(sentence) and CUSTOMER_OR_REVENUE_RE.search(sentence))
            or SMART_PRODUCT_RE.search(sentence)
            or (
                platform_digital
                and PLATFORM_VALUE_RE.search(sentence)
            )
        )
    )

    firm_signal = bool(
        digital_relevance
        and focal_firm
        and not business_purpose
        and (PLAN_RE.search(sentence) or GENERIC_HYPE_RE.search(sentence))
        and not accounting
        and not negated
    )
    implemented_business_signal = bool(
        digital_relevance
        and business_purpose
        and BUSINESS_IMPLEMENTATION_RE.search(sentence)
        and not negated
    )
    concrete_intent_signal = bool(
        digital_relevance
        and business_purpose
        and focal_firm
        and CONCRETE_INTENT_RE.search(sentence)
        and not negated
    )
    market_signal = bool(
        substantive or firm_signal or implemented_business_signal or concrete_intent_signal
    )

    generic_hype = bool(digital_relevance and GENERIC_HYPE_RE.search(sentence) and not substantive)
    firm_hype = bool(firm_signal and not substantive and not business_purpose)
    boilerplate = bool(generic_hype or firm_hype)

    digital_sentence = bool(digital_relevance)
    if business_purpose and (strong_digital or online_digital or platform_digital):
        digital_sentence = True
    if fourth_ir:
        digital_sentence = True

    return {
        "digital_sentence_v2": int(digital_sentence),
        "substantive_digital_sentence_v2": int(substantive),
        "bmi_sentence_v2": int(bmi),
        "market_signal_sentence_v2": int(market_signal),
        "boilerplate_digital_sentence_v2": int(boilerplate),
        "v2_accounting_noise": int(accounting),
        "v2_name_collision": int(name_only or collision),
        "v2_stale_history": int(stale),
        "v2_business_purpose": int(business_purpose),
        "v2_generic_context": int(generic_context),
        "v2_specific_plan": int(specific_plan),
        "v2_external_company_context": int(external_company_context),
    }

CLEAN_FOCAL_RE = re.compile(
    r"\ub2f9\uc0ac|\ub2f9\ud68c\uc0ac|\ud68c\uc0ac\ub294|\ubcf8\uc0ac\ub294|\uc6b0\ub9ac\s*\ud68c\uc0ac|"
    r"\ub2f9\s*\uadf8\ub8f9|\uc5f0\uacb0\ud68c\uc0ac|\uc885\uc18d\ud68c\uc0ac"
)

MARKET_TREND_RE = re.compile(
    r"\uc2dc\uc7a5\uc870\uc0ac|\ubcf4\uace0\uc11c\uc5d0\s*\ub530\ub974\uba74|\uac83\uc73c\ub85c\s*(?:\uc804\ub9dd|\uc608\uc0c1)|"
    r"\uc2dc\uc7a5\s*\uaddc\ubaa8|\uc131\uc7a5\ub960|\uc218\uc694.{0,30}\uc99d\uac00|\uc0b0\uc5c5\uc740|\uc2dc\uc7a5\uc740|"
    r"\uae30\uc220\uc774\s*\ubc1c\uc804\ud568\uc5d0\s*\ub530\ub77c|\uc9d1\uc911\ub3c4\uac00\s*\uc804\ud658"
)

EXTERNAL_ACTOR_RE = re.compile(
    r"(?<![A-Za-z])[A-Za-z][A-Za-z0-9.\-]{1,30}\s*\uc5d0\uc11c.{0,100}(?:\uac1c\ubc1c|\uc0dd\uc0b0|\ucd9c\uc2dc|\uc81c\uacf5)"
)

GENERIC_EXTERNAL_ACTOR_RE = re.compile(
    r"(?:\ube45\ud14c\ud06c\s*\uae30\uc5c5\ub4e4|\uae30\uc5c5\ub4e4|\uc5c5\uccb4\ub4e4|IT\uc11c\ube44\uc2a4\s*\uc5c5\uccb4\ub4e4|"
    r"\ud1b5\uc2e0\uc0ac|\ud1b5\uc2e0\uc0ac\uc5c5\uc790|\uace0\uac1d\uc0ac|\ud3ec\ud138\s*\ud50c\ub7ab\ud3fc\ub4e4).{0,80}"
    r"(?:\uac1c\ubc1c|\ub3c4\uc785|\uc6b4\uc601|\uc81c\uacf5|\uad6c\ucd95|\ud22c\uc790|\ucd9c\uc2dc|\uc0c1\uc6a9\ud654)"
)

STATIC_SCOPE_RE = re.compile(
    r"(?:\uac1c\ubc1c|\uc81c\uc870)\s*\ubc0f\s*\ud310\ub9e4(?:\s*\uc0ac\uc5c5)?\s*$|"
    r"\uc0ac\uc5c5\s*\ubaa9\uc801|\uc0ac\uc5c5\uc758\s*\uac1c\uc694|\uc0ac\uc5c5\uc758\s*\ub0b4\uc6a9\s*$|"
    r"\uac1c\uc694\s*(?:\ub2f9\uc0ac|\ud68c\uc0ac)\ub294|\uc9c0\ubc30\ud68c\uc0ac\s*\ubc0f\s*\uc885\uc18d\ud68c\uc0ac\ub294|"
    r"\uacf5\uc2dc\ub300\uc0c1\uc0ac\uc5c5\uad6c\ubd84|\ud310\ub9e4\uacbd\ub85c|"
    r"\uc790\uc6d0\s*\uc870\ub2ec\s*\uc0c1\ud669|\uc8fc\ub825\s*\uc81c\ud488(?:\uc740|\uc73c\ub85c)|"
    r"\uc18c\ud504\ud2b8\uc6e8\uc5b4.{0,60}(?:\uacf5\uae09\uc5c5|\ud310\ub9e4\uc5c5)\s*\d*\.?\s*$"
)

SEGMENT_LIST_RE = re.compile(
    r"\uc0ac\uc5c5\ubd80\ubb38\ubcc4\s*\ud604\ud669|\uc0ac\uc5c5\ubd80\ubb38.{0,100}(?:\uad6c\uc131|\ud604\ud669)|"
    r"\ubd80\ubb38\uc73c\ub85c\s*\uad6c\uc131|\uc8fc\uc694\s*\uc81c\ud488.{0,80}\ud604\ud669|"
    r"\ubd80\ubb38\ubcc4\s*\uc8fc\uc694\s*\uc81c\ud488|\uc8fc\uc694\s*\uc0ac\uc5c5\uc758\s*\ub0b4\uc6a9|"
    r"\ud310\ub9e4\uacbd\ub85c|\ud310\ub9e4\uc804\ub7b5\s*\uc0ac\uc5c5\ubd80\ubb38|(?:\u2192.{0,160}){3}"
)

ACTIVE_CLEAN_RE = re.compile(
    r"\uc6b4\uc601\s*\uc911|\uc6b4\uc601(?:\ud558|\ud574\uc624)|\uc81c\uacf5\s*\uc911|\ud310\ub9e4\s*\uc911|\uc2dc\ud310\s*\uc911|"
    r"(?<!\ucc3d)\ucd9c\uc2dc|\ub860\uce6d|\uc624\ud508|\uac1c\uc7a5|\uc124\ub9bd|\ud569\ubcd1|\uccb4\uacb0|\uc644\ub8cc|\uc778\uc218|\ucde8\ub4dd|"
    r"\uad6c\ucd95(?:\ud558|\ud588|\ub418|\uc911|\uc644\ub8cc)|\uad6c\ucd95.{0,30}(?:\uc9c4\ud589|\uc218\ud589)|"
    r"\ud22c\uc790(?:\ub97c|\ub3c4|\uac00)?\s*(?:\ud558\uc600|\ud588|\ud558\uace0|\ud560|\uc911|\uc9c4\ud589|\uc9d1\ud589|\uacc4\ud68d|\ud655\ub300|\uc2b9\uc778)|\ub3c4\uc785(?:\ud558|\ud588|\ub418|\uc911|\uc644\ub8cc)|"
    r"\uac1c\ubc1c(?:\ud558|\ud588|\ud574\uc624|\uc911|\uc644\ub8cc)|\uac1c\ubc1c.{0,30}(?:\uc9c4\ud589|\uc218\ud589|\uc644\ub8cc)|"
    r"\uc9c4\ud589\s*\uc911.{0,30}\uac1c\ubc1c|\ud604\uc7ac.{0,80}\uac1c\ubc1c|\uc5f0\uad6c\uac1c\ubc1c\s*(?:\uc218\ud589|\uc9c4\ud589)|"
    r"(?:\uc5f0\uad6c\uacfc\uc81c|\uc790\uccb4\uacfc\uc81c|\uac1c\ubc1c\uc2e4\uc801|\uc5f0\uad6c\uac1c\ubc1c\uc2e4\uc801)|"
    r"\uacf5\uae09.{0,20}(?:\uc911|\ub418|\ud558|\uc2dc\uc791)|\ub0a9\ud488(?:\ud558|\uc911)|"
    r"(?:\uc11c\ube44\uc2a4|\uc194\ub8e8\uc158).{0,8}\uc81c\uacf5(?:\ud558\uace0|\ud574\uc624|\uc911)|"
    r"\ud310\ub9e4.{0,20}(?:\ud1b5\ud574|\ub9e4\ucd9c)|\ub9e4\ucd9c.{0,15}(?:\ucc3d\ucd9c|\ubc1c\uc0dd)|"
    r"\ud504\ub85c\uc81d\ud2b8\ub97c?\s*\uc218\ud589|\uacc4\uc57d.{0,20}(?:\uccb4\uacb0|\ub9fa)|\ucd94\uc9c4\s*(?:\ud558\uae30\ub85c|\uacc4\ud68d|\uc911|\ud558\uace0)|"
    r"(?:\uc804\ub7b5|\uacc4\ud68d|\uc608\uc815|\ubaa9\ud45c).{0,60}(?:\uad6c\ucd95|\uac15\ud654|\ud655\ub300|\uc804\ud658|\ub3c4\uc785|\uac1c\ubc1c|\ucd9c\uc2dc)|"
    r"(?:\uad6c\ucd95|\uac15\ud654|\ud655\ub300|\uc804\ud658|\ub3c4\uc785|\uac1c\ubc1c|\ucd9c\uc2dc).{0,45}(?:\uacc4\ud68d|\uc608\uc815|\ucd94\uc9c4|\ud558\uaca0\uc2b5\ub2c8\ub2e4|\ud558\uae30\ub85c)|"
    r"\uc785\uc810.{0,20}(?:\uc911|\uc644\ub8cc)|\uc9c4\ucd9c(?:\ud558|\uc911)|\ubaa8\uc0c9\s*\uc911|"
    r"(?:\uac1c\ubc1c|\uacf5\uae09|\uc6b4\uc601|\ud310\ub9e4|\uc11c\ube44\uc2a4).{0,20}\uc2dc\uc791"
)

HIGH_CONFIDENCE_ACTION_RE = re.compile(
    r"\uc5f0\uad6c\uacfc\uc81c|\uc790\uccb4\uacfc\uc81c|\uac1c\ubc1c\uc2e4\uc801|\uc5f0\uad6c\uac1c\ubc1c\uc2e4\uc801|"
    r"\uac1c\ubc1c(?:\ud558\uc600|\ud588|\ud558\uace0|\uc911|\uc644\ub8cc|\uc9c4\ud589)|\uc9c4\ud589\s*\uc911.{0,30}\uac1c\ubc1c|"
    r"\ud604\uc7ac.{0,80}\uac1c\ubc1c|\uad6c\ucd95(?:\ud558\uc600|\ud588|\ud558\uace0|\uc644\ub8cc|\uc911)|\ub3c4\uc785(?:\ud558\uc600|\ud588|\ud558\uace0|\uc644\ub8cc|\uc911)|"
    r"\uacc4\uc57d.{0,25}(?:\uccb4\uacb0|\ub9fa)|\ud22c\uc790.{0,15}(?:\uc9d1\ud589|\uc644\ub8cc|\uc2b9\uc778)|"
    r"(?<!\ucc3d)\ucd9c\uc2dc(?:\ud558|\ud588|\ud560|\uc911|\uc608\uc815)?|\ub860\uce6d|\uc624\ud508|\uac1c\uc7a5|\uc124\ub9bd|\ud569\ubcd1|\uc778\uc218|"
    r"\uc6b4\uc601(?:\ud558\uace0|\ud574\uc624|\uc911)|(?:\uc11c\ube44\uc2a4|\uc194\ub8e8\uc158).{0,8}\uc81c\uacf5(?:\ud558\uace0|\ud574\uc624|\uc911)|"
    r"(?:\uc81c\ud488|\uc11c\ube44\uc2a4|\uc194\ub8e8\uc158|\uc7a5\ube44|\uc2dc\uc2a4\ud15c).{0,35}\uacf5\uae09(?:\ud558\uace0|\uc911|\ub418)|\ub0a9\ud488(?:\ud558\uace0|\uc911)|"
    r"\uc804\ub7b5\uc801\s*\uc81c\ud734|\ucd94\uc9c4\s*\ud558\uae30\ub85c|"
    r"(?:\uc804\ub7b5|\uacc4\ud68d).{0,60}(?:\uad6c\ucd95|\uac15\ud654|\ud655\ub300|\uc804\ud658|\ub3c4\uc785|\uac1c\ubc1c|\ucd9c\uc2dc)"
)

PRODUCT_REFERENCE_RE = re.compile(
    r"\ud3ec\ud2b8\ud3f4\ub9ac\uc624\s*(?:\.jpg)?|\ud65c\uc6a9\ubd84\uc57c\s*(?:\.jpg)?|"
    r"\uc81c\ud488\uad70\s*(?:\uc18c\uac1c|\ud604\ud669)|\uc81c\ud488\ubcc4\s*\ud604\ud669"
)

NON_DIGITAL_PLATFORM_RE = re.compile(
    r"(?:\ubc14\uc774\uc624|\uc784\uc0c1|\uc2e0\uc57d|\uc81c\uc57d|\uc0c1\uc6a9\uae30\uc220|\uc5f0\uad6c).{0,35}\ud50c\ub7ab\ud3fc|"
    r"\ud50c\ub7ab\ud3fc\s*\ud615\uc2dd\uc73c\ub85c\s*\uacf5\uc815\ub77c\uc778|(?:\uacf5\uc815\ub77c\uc778|\uc784\uac00\uacf5|2\ucc28\uc804\uc9c0\uc18c\uc7ac).{0,40}\ud50c\ub7ab\ud3fc"
)

DIGITAL_PLATFORM_QUALIFIER_RE = re.compile(
    r"AI|\uc778\uacf5\uc9c0\ub2a5|\ub370\uc774\ud130|\uc628\ub77c\uc778|\uc18c\ud504\ud2b8\uc6e8\uc5b4|IT|\ud074\ub77c\uc6b0\ub4dc|\ub514\uc9c0\ud138|IoT"
)

VAGUE_STRATEGY_RE = re.compile(
    r"\ub178\ub825\ud558\uc600|\ub9e4\uc9c4|\uc2dc\uc7a5\uc744?\s*\uc120\ub3c4|\uc8fc\uc5ed|\ucc45\uc784.{0,20}\ub2e4\ud558|"
    r"\ucd5c\uace0\uc758\s*\uae30\uc220\uc744?\s*\ubcf4\uc720"
)

DIGITAL_DEMAND_EXPOSURE_RE = re.compile(
    r"(?:5G|AI|\uc778\uacf5\uc9c0\ub2a5|\uc790\uc728\s*\uc8fc\ud589).{0,120}(?:\uc218\uc694|\uc2dc\uc7a5).{0,120}"
    r"(?:\uc18c\uc7ac|\ud654\ud559|\ubd80\ud488|\uc6d0\ub8cc|\ubc18\ub3c4\uccb4\s*\uacf5\uc815)|"
    r"(?:\ubc18\ub3c4\uccb4\s*\uacf5\uc815\uc6a9\s*\ud654\ud559\s*\uc18c\uc7ac).{0,120}(?:\uc218\uc694|5G|AI)"
)

CUSTOMER_OR_COMPETITOR_CONTEXT_RE = re.compile(
    r"(?:\uace0\uac1d|\ubc29\uc1a1/\ud1b5\uc2e0\uc0ac\uc5c5\uc790).{0,240}(?:\ud22c\uc790|\ud655\ub300).{0,120}\uc804\ub9dd|"
    r"(?:\ub124\uc774\ubc84|\uce74\uce74\uc624).{0,500}(?:\ub124\uc774\ubc84|\uce74\uce74\uc624)"
)

FORMER_BUSINESS_RE = re.compile(
    r"\uc124\ub9bd\s*(?:\ub2f9\uc2dc|\ubc30\uacbd)|\uc131\uc7a5\s*\uacfc\uc815|\ud569\ubcd1\s*\uc804|\ud569\ubcd1\uc804|\uacfc\uac70.{0,40}\uc8fc\ub41c\s*\uc0ac\uc5c5|"
    r"\uc18c\ud504\ud2b8\uc6e8\uc5b4.{0,100}\ubcc0\uacbd\ub418\uc5c8"
)

CLEAN_ACCOUNTING_OR_ENTITY_LIST_RE = re.compile(
    r"\ub300\uc5ec\uae08|\ud68c\uc218\uac00\ub2a5\uc131|\ucda9\ub2f9\uae08|\ubb34\ud615\uc790\uc0b0|\ucde8\ub4dd\uc6d0\uac00|"
    r"\uc5f0\uacb0\uc81c\uc678|\uc5f0\uacb0\uc5d0\s*\ud3ec\ud568|\uc2e0\uaddc\ub85c\s*\uc5f0\uacb0|\uc9c0\ubd84\uc728\s*\ubcc0\ub3d9|"
    r"\uccad\uc0b0\uc73c\ub85c\s*\uc778\ud55c\s*\uc81c\uc678|\uc8fc\uc694\s*\uc885\uc18d\uae30\uc5c5|\ud2b9\uc218\uad00\uacc4\uc790|"
    r"\uc9c0\ubd84\ubc95|\uc720\uc0c1\uc99d\uc790|\uc8fc\uc2dd.{0,30}\ucde8\ub4dd|\uae30\ucd08.{0,30}\ucde8\ub4dd.{0,30}\ucc98\ubd84|"
    r"\uc2e0\uaddc\uc124\ub9bd\uc5d0\s*\ub530\ub978\s*\uc9c0\ubc30\ub825|\uc7ac\ubb34\uc0c1\ud0dc\ud45c|\ucd9c\uc790\ubaa9\uc801|\uc7a5\ubd80\uac00\uc561|"
    r"\uc190\uc0c1\ud3c9\uac00|\uc190\uc0c1\uc744\s*\uc778\uc2dd|\uae30\uc5c5\ud68c\uacc4\uae30\uc900\uc11c|\uc218\ud589\uc758\ubb34|"
    r"\uc9c0\ubc30\ub825\uc744\s*\ud589\uc0ac|\uc885\uc18d\uae30\uc5c5\uc73c\ub85c\s*\ubd84\ub958|\ub2f9\uae30\s*\uc911\s*\uc885\uc18d\uae30\uc5c5|\uc778\uc801\ubd84\ud560|"
    r"\ud1b5\uc81c\uc758\s*\uc774\uc804|\uc218\uc775\uc774\s*\uc778\uc2dd|\uc218\uc775\s*\uc778\uc2dd\uc2dc\uae30"
)

def clean_stale_history(sentence: str, report_year: int) -> bool:
    years = [int(value) for value in re.findall(r"(?:19|20)\d{2}", sentence)]
    short_years = [
        2000 + int(value)
        for value in re.findall(r"(?<!\d)(\d{2})\s*\ub144(?:\ub3c4)?", sentence)
        if int(value) <= report_year % 100
    ]
    years.extend(short_years)
    if not years or max(years) > report_year - 2:
        return False
    current_marker = re.search(
        r"\ud604\uc7ac|\ub2f9\uae30|\uc9c0\uc18d\uc801|\uc6b4\uc601\s*(?:\uc911|\ud558\uace0)|\uac1c\ubc1c\s*\uc911|\uacf5\uae09\s*\uc911",
        sentence,
    )
    return not bool(current_marker)

def classify_sentence_v4(sentence: str, report_year: int, corp_name: str) -> dict[str, Any]:
    labels = classify_sentence_v2(sentence, report_year, corp_name)
    compact_sentence = re.sub(r"\s+", "", sentence)
    compact_name = re.sub(r"\(\uc8fc\)|\uc8fc\uc2dd\ud68c\uc0ac|\s", "", str(corp_name or ""))
    focal = bool(CLEAN_FOCAL_RE.search(sentence) or (len(compact_name) >= 2 and compact_name in compact_sentence))
    active_clean = bool(ACTIVE_CLEAN_RE.search(sentence))
    high_confidence_action = bool(HIGH_CONFIDENCE_ACTION_RE.search(sentence))
    implementation_evidence = bool(active_clean and (focal or high_confidence_action))
    # Forecasts and industry descriptions remain non-substantive even when a
    # sentence mentions the focal firm, unless it also states a concrete act.
    market_trend_without_firm = bool(
        MARKET_TREND_RE.search(sentence)
        and (not focal or not implementation_evidence)
    )
    external_actor_without_firm = bool(
        (EXTERNAL_ACTOR_RE.search(sentence) or GENERIC_EXTERNAL_ACTOR_RE.search(sentence))
        and not focal
    )
    static_scope = bool(
        (STATIC_SCOPE_RE.search(sentence) and not implementation_evidence)
        or (PRODUCT_REFERENCE_RE.search(sentence) and not focal)
    )
    segment_list = bool(SEGMENT_LIST_RE.search(sentence))
    nondigital_platform = bool(
        NON_DIGITAL_PLATFORM_RE.search(sentence)
        and not DIGITAL_PLATFORM_QUALIFIER_RE.search(sentence)
    )
    missing_implicit_implementation = bool(
        labels.get("substantive_digital_sentence_v2")
        and not implementation_evidence
    )
    vague_strategy = bool(VAGUE_STRATEGY_RE.search(sentence) and not implementation_evidence)
    demand_exposure = bool(DIGITAL_DEMAND_EXPOSURE_RE.search(sentence))
    customer_or_competitor_context = bool(CUSTOMER_OR_COMPETITOR_CONTEXT_RE.search(sentence))
    former_business = bool(FORMER_BUSINESS_RE.search(sentence))
    accounting_or_entity_list = bool(CLEAN_ACCOUNTING_OR_ENTITY_LIST_RE.search(sentence))
    stale_history = clean_stale_history(sentence, int(report_year))
    veto_substance = bool(
        market_trend_without_firm or external_actor_without_firm or static_scope or segment_list
        or nondigital_platform or missing_implicit_implementation or vague_strategy
        or demand_exposure or customer_or_competitor_context or former_business
        or accounting_or_entity_list or stale_history
    )
    if veto_substance:
        labels["substantive_digital_sentence_v2"] = 0
        labels["bmi_sentence_v2"] = 0
        labels["market_signal_sentence_v2"] = 0
    if nondigital_platform:
        labels["digital_sentence_v2"] = 0
        labels["boilerplate_digital_sentence_v2"] = 0
    labels["v4_market_trend_without_firm"] = int(market_trend_without_firm)
    labels["v4_external_actor_without_firm"] = int(external_actor_without_firm)
    labels["v4_static_scope_or_segment"] = int(static_scope or segment_list)
    labels["v4_nondigital_platform"] = int(nondigital_platform)
    labels["v4_missing_implicit_implementation"] = int(missing_implicit_implementation)
    labels["v4_vague_strategy"] = int(vague_strategy)
    labels["v4_digital_demand_exposure"] = int(demand_exposure)
    labels["v4_customer_or_competitor_context"] = int(customer_or_competitor_context)
    labels["v4_former_business"] = int(former_business)
    labels["v4_accounting_or_entity_list"] = int(accounting_or_entity_list)
    labels["v4_high_confidence_action"] = int(high_confidence_action)
    labels["v4_stale_history"] = int(stale_history)
    return labels

# Shared definitions used by the targeted corrections

def correction_rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)

DIGITAL = correction_rx(r"인공\s*지능|기계\s*학습|딥\s*러닝|머신\s*러닝|생성형|빅\s*데이터|데이터\s*(?:분석|수집|통합|가공|인프라|처리|센터|플랫폼|관리|서비스)|디지털|소프트웨어|클라우드|온라인|이커머스|전자\s*(?:상거래|결제|문서|계약|서명)|간편\s*결제|정보\s*(?:시스템|보호|보안|기술)|전산|블록\s*체인|메타버스|사물\s*인터넷|증강\s*현실|가상\s*현실|자동화|스마트\s*(?:공장|팩토리|폰|홈|기기|기술|물류|솔루션)|로봇|자율\s*주행|모바일|앱\s*(?:서비스|개발|출시|운영|설치|기반|이용)|어플리케이션|애플리케이션|(?<![A-Za-z0-9])(?:AI|ICT|IT|IoT|ERP|MES|WMS|SCM|CRM|RPA|SaaS|PaaS|IaaS|SW|SDK|API|ICT|5G|4G|LTE|ICT|ICT|CCTV|OCR|NFT|OTT|AR|VR|XR)(?![A-Za-z0-9])")

NEGATED = correction_rx(r"(?:도입|운영|개발|출시|제공|공급|추진)(?:을|를)?\s*(?:하지\s*않|하지\s*못|중단|철회|보류|취소)|(?:없습니다|않았습니다|계획\s*없)")

FORMER = correction_rx(r"사업\s*(?:중단|종료|매각|철수)|합병\s*(?:전|이전)|과거\s*사례|설립\s*당시")

FOCAL = correction_rx(r"당\s*(?:사|회사|그룹|법인)|우리\s*회사|본\s*회사|자\s*사|당해\s*법인|당사의\s*(?:사업부|종속회사)|연결\s*(?:대상\s*)?종속\s*회사|(?:회사는|본사는|그룹은)(?![가-힣])")

ACTION = correction_rx(r"(?:개발|구축|도입|설치|전환|자동화|개선|확대|적용|활용|운영|제공|공급|판매|납품|수출|개설|오픈|출시|론칭|런칭|상용화|배포|서비스|통합|고도화|생산|제조|수행|투자|착수|시행|집행)(?:\s*(?:하였|했|하여|하고|해\s*왔|해\s*오|해\s*당|함으로|합니다|한다|합니다|하였다|하였|하였으며|한\s|중|완료|되었|됐|되어|되는|을\s*(?:시작|완료)|를\s*(?:시작|완료)|사업을\s*영위|실적)|하(?:며|여|고|여서|여왔|기\s*시작))|(?:출시|론칭|런칭|상용화|오픈)\s*(?:이후|한|해|에\s*성공)|(?:계약|협약|약정)(?:을|를)?\s*(?:체결|맺)|(?:회원|가입자|이용자|사용자|다운로드).{0,30}(?:돌파|달성)|매출(?:이|을)?\s*(?:발생|달성|기록)|(?:출시|공급|납품|구축|도입|개발|판매|운영|상용화)\s*$")

COMMITMENT = correction_rx(r"승인\s*(?:받|됐|되|완료)|이사회.{0,25}(?:의결|승인)|계약(?:을|를)?\s*(?:체결|맺)|확정\s*(?:했|하였|되었|됐)|수주\s*(?:했|하였|성공)|투자\s*(?:집행|확정|승인)|공사\s*착공|개발\s*착수")

CONTINUING = correction_rx(r"현재|당기|계속|지속|운영\s*중|운영하고|제공하고|공급하고|판매하고|진행\s*중|사용\s*중|당해\s*연도")

YEAR = correction_rx(r"(?<!\d)(?:(19\d\d|20\d\d)|['’](\d\d))\s*년")

PRODUCT_TECH = correction_rx(r"웹툰\s*(?:플랫폼|서비스)|콘텐츠\s*(?:플랫폼|스트리밍)|웹\s*(?:서비스|사이트|기반|솔루션)|모바일\s*게임|온라인\s*게임|비대면\s*플랫폼|스테이블\s*코인|가상\s*자산\s*(?:거래|플랫폼)|결제\s*플랫폼|생체\s*인증|안면\s*인식|기계\s*시각|머신\s*비전|양자\s*내성\s*암호|스마트\s*팩토리|전자\s*정부|인터넷\s*(?:기반|판매|쇼핑|서비스)|(?<![A-Za-z0-9])(?:PQC|MRP|DID|HIS|SI|IoT|AI|KIOSK)(?![A-Za-z0-9])")

def company_alias(name: str) -> str:
    return re.sub(r"주식회사|\(주\)|㈜|\s+", "", name).casefold()

# Original targeted corrections

# Explicit local links prevent a digital noun, a third-party name, or an offer
# cue elsewhere in the sentence from deciding the classification on its own.
BIO_PLATFORM = re.compile(r"(?:RNAi|mRNA|siRNA|핵산|항체|세포|백신|신약|치료제|임상|바이오|제약)(?:(?![.!?;]).){0,30}플랫폼|플랫폼(?:(?![.!?;]).){0,30}(?:백신|신약|치료제|RNAi|mRNA)", re.I)
DIGITAL_BIO = re.compile(r"(?:딥러닝|인공지능|머신러닝|(?<![A-Za-z0-9])AI(?![A-Za-z0-9])|클라우드|소프트웨어|디지털|데이터\s*분석|온라인)(?:\s*(?:기반|기술|를|을|로))?.{0,35}(?:분석|예측|설계|발굴|서비스|개발|구축|운영|플랫폼)|(?:의료|바이오).{0,25}(?:데이터\s*플랫폼|AI\s*플랫폼)", re.I)

THIRD_PARTY = re.compile(r"(?:^|[\s(])(?P<actor>[A-Z][A-Za-z0-9.\-&]*(?:[ ]+[A-Z][A-Za-z0-9.\-&]*){0,3}|고객사|경쟁사|협력사|거래처|타사|타기업|정부|산업계|업계|시장|[가-힣]{2,15}\s*(?:㈜|\(주\)|주식회사))(?:은|는|이|가|에서)(?=\s|[,(:])")
TECH_ACTORS = {"ai", "it", "iot", "ict", "erp", "mes", "wms", "sw", "api", "crm", "rpa", "saas", "ar", "vr", "pqc", "5g"}
OTHER_ACTION = re.compile(r"개발|출시|도입|공개|운영|제공|공급|판매|구축|투자|확대|상용화|추진|적용|생산|발표|성장")
OWN_PARTICIPATION = re.compile(r"(?:와|과)\s*(?:공동|함께)|당사에|당사와|당사로|당사로부터|당사\s*(?:또한|역시)|(?:당사|자사)의?\s*(?:계약|공급|개발|서비스|출시|제품|사업|운영|역할)")
ACTOR_IS_CUSTOMER_RELATIVE = re.compile(r"^\s*(?:필요로\s*하는|요구하는|요청한|사용할|사용하는|원하는|이용하는)")

RECIPIENT = r"(?:고객(?:사)?|소비자|기업(?:들)?|업체(?:들)?|기관(?:들)?|병원(?:들)?|학교(?:들)?|수요처|외부\s*(?:고객|기업|사용자))(?:에게|에|을\s*대상으로|를\s*대상으로)"
OBJECT = r"(?:솔루션|시스템|소프트웨어|앱|애플리케이션|서비스|제품|장비|플랫폼|채널)"
DELIVERY = r"(?:공급|제공|판매|납품|수출)(?:\s*(?:하였|했|해\s*왔|하고|해\s*오|함|한다|합니다|중|계약을\s*체결)|\s*을\s*시작|\s*를\s*시작)"
OFFER = re.compile(rf"{RECIPIENT}.{{0,85}}{OBJECT}.{{0,50}}{DELIVERY}|{OBJECT}.{{0,85}}{RECIPIENT}.{{0,48}}{DELIVERY}|{OBJECT}.{{0,24}}{DELIVERY}.{{0,35}}{RECIPIENT}", re.I)
LAUNCH_AND_CUSTOMERS = re.compile(r"(?:출시|론칭|런칭|개설|상용화).{0,115}(?:회원|가입자|이용자|다운로드).{0,28}(?:돌파|달성|확보|증가)|(?:회원|가입자|이용자|다운로드).{0,45}(?:돌파|달성|확보).{0,55}(?:출시|론칭|런칭|개설|상용화)")
OFFER_CUE = re.compile(r"(?:공급|납품|제공|판매|수출)\s*(?:하|했|해|중|을|를)|회원|가입자|이용자|다운로드")
VAGUE_OR_PLAN = re.compile(r"(?:검토|계획|예정|목표|전망|모색|기대)(?:입니다|하고\s*있|하고있|중|이며|으로|이라고|이다)?")
HARD_NOISE = re.compile(r"이연\s*법인세|사외이사\s*보수|회계기준서|주요\s*경력|임원\s*현황|감사보고서\s*양식")


class Correction(NamedTuple):
    reason: str
    digital: int
    substantive: int
    bmodd: int


def propose_v1(text: str, year: int, alias: str) -> Correction | None:
    if "플랫폼" in text and BIO_PLATFORM.search(text) and not DIGITAL_BIO.search(text):
        # Keep an independent digital action in a mixed sentence.
        dig = DIGITAL.search(text) or PRODUCT_TECH.search(text)
        if not dig or not (FOCAL.search(text) and ACTION.search(text)):
            return Correction("exclude_nondigital_biomedical_platform", 0, 0, 0)

    # Only a syntactically marked actor near the start can trigger the veto.
    # Its name cannot be the focal firm, and mixed own/partner acts are deferred.
    third_party = THIRD_PARTY.search(text, 0, min(len(text), 105))
    if third_party:
        actor = company_alias(third_party.group("actor"))
        tail = text[third_party.end():]
        is_other = actor not in TECH_ACTORS and (not alias or actor != alias)
        if (is_other and not ACTOR_IS_CUSTOMER_RELATIVE.search(tail) and not FOCAL.search(text) and not OWN_PARTICIPATION.search(text)
                and OTHER_ACTION.search(tail) and (DIGITAL.search(tail) or PRODUCT_TECH.search(tail))):
            return Correction("exclude_third_party_activity", 1, 0, 0)

    if not OFFER_CUE.search(text):
        return None
    offer = OFFER.search(text)
    launch = LAUNCH_AND_CUSTOMERS.search(text)
    if not (offer or launch):
        return None
    if HARD_NOISE.search(text) or NEGATED.search(text) or FORMER.search(text):
        return None
    if not (DIGITAL.search(text) or PRODUCT_TECH.search(text)):
        return None
    years = [int(long) if long else 2000 + int(short) for long, short in YEAR.findall(text)]
    if years and min(years) > year:
        return None
    if years and max(years) < year and not CONTINUING.search(text):
        return None
    if not launch and VAGUE_OR_PLAN.search(text) and not (CONTINUING.search(text) or COMMITMENT.search(text)):
        return None
    return Correction("include_own_customer_digital_offering", 1, 1, 1)


def label(substantive: int, bmodd: int) -> str:
    if bmodd:
        return "BMODD"
    return "NonBMODD" if substantive else EXCLUDE

# Additional corrections introduced in v2

# Require an actual contract for a named digital solution. This can override
# the prior market-heading false positive but does not override a named actor.
OWN_SUPPLY_CONTRACT = re.compile(
    r"(?:[가-힣A-Za-z0-9ㆍ-]{2,})(?:와|과)\s+[^.!?;]{0,85}"
    r"(?:디지털\s*(?:솔루션|시스템|서비스)|AI\s*(?:솔루션|시스템)|소프트웨어)"
    r"[^.!?;]{0,68}(?:(?:병원|고객사|업체|기업|기관)(?:에|에게)\s*)"
    r"(?:독점\s*)?(?:공급|납품|제공)하는\s*계약(?:을)?\s*체결"
)

DEFINITION = re.compile(
    r"^\s*(?:SaaS|PaaS|IaaS|클라우드\s*컴퓨팅|구독형\s*소프트웨어)(?:란|은|는)"
    r"(?:(?![.!?](?:\s|$)).){0,220}(?:모델로|방식으로서|뜻하며|의미하며|정의되며|서비스로서)"
    r"(?:(?![.!?](?:\s|$)).){0,220}(?:등이\s*대표적|(?:대표적인|주요)\s*(?:서비스|사례)|예를\s*들어)", re.I
)
OWN_ACTION = re.compile(
    r"(?:당사|본사|우리\s*회사|자사|연결\s*회사)(?:는|가|의)?[^.!?;]{0,95}"
    r"(?:출시|상용화|개발|제공|공급|판매|납품|운영|구축)\s*(?:하|했|해|중|완료)"
)

DELIVERY_WITH_CUSTOMER = re.compile(
    r"(?:고객사(?:들)?(?:가|이|들이)\s*(?:필요로\s*하는|요구하는)|"
    r"(?:기업|업체|기관|고객사)(?:들)?(?:과|와)\s*(?:협업|협력)하여)"
    r"[^.!?;]{0,120}(?:솔루션|서비스|시스템|장비|소프트웨어)(?:을|를)?"
    r"[^.!?;]{0,35}(?:납품|공급|제공)\s*(?:하고\s*있|하고있|하였|했|합니다|한다)"
)
FORMAL_RELEASE = re.compile(r"정식\s*(?:출시|론칭|런칭)\s*(?:되었|됐|하였|했|하였으며|했습니다)")
DIGITAL_PRODUCT = re.compile(r"(?:블록\s*체인|모바일|온라인|AI|인공지능)[^.!?;]{0,42}(?:게임|앱|소프트웨어|솔루션|제품|서비스|플랫폼)", re.I)
MARKET_RELEASE = re.compile(r"글로벌|시장|국가|지역\s*출시|국내|해외")


def propose_v2(text: str, year: int, alias: str) -> Correction | None:
    baseline = propose_v1(text, year, alias)
    third_party = THIRD_PARTY.search(text, 0, min(len(text), 105))

    if baseline and baseline.reason == "exclude_third_party_activity":
        if (third_party and third_party.group("actor") == "시장"
                and OWN_SUPPLY_CONTRACT.search(text) and not (NEGATED.search(text) or FORMER.search(text))):
            return Correction("include_own_digital_contract_despite_market_heading", 1, 1, 1)
        return baseline
    if baseline and not baseline.substantive:
        return baseline

    if DEFINITION.search(text) and not (FOCAL.search(text) or OWN_ACTION.search(text)):
        return Correction("exclude_generic_definition_with_third_party_examples", 1, 0, 0)
    if baseline:
        return baseline
    if NEGATED.search(text) or FORMER.search(text) or HARD_NOISE.search(text):
        return None
    if third_party:
        actor = company_alias(third_party.group("actor"))
        tail = text[third_party.end():]
        if (actor != alias and actor not in TECH_ACTORS
                and not ACTOR_IS_CUSTOMER_RELATIVE.search(tail)):
            return None

    delivery = DELIVERY_WITH_CUSTOMER.search(text)
    if delivery and (DIGITAL.search(delivery.group()) or PRODUCT_TECH.search(delivery.group())):
        years = [int(long) if long else 2000 + int(short) for long, short in YEAR.findall(text)]
        if not years or max(years) == year:
            return Correction("include_actual_delivery_of_digital_solution_to_customer", 1, 1, 1)

    product = DIGITAL_PRODUCT.search(text)
    if product:
        for date in YEAR.finditer(text, product.start()):
            long, short = date.groups()
            release_year = int(long) if long else 2000 + int(short)
            release_description = text[date.end():date.end() + 95]
            if (release_year == year and FORMAL_RELEASE.search(release_description)
                    and MARKET_RELEASE.search(release_description)):
                return Correction("include_dated_formal_launch_of_digital_product", 1, 1, 1)
    return None

# Additional corrections introduced in v3

NAMED_LAUNCH = re.compile(
    r"^[^.!?;]{0,105}['‘“\"][^'’”\"\n]{2,70}['’”\"]\s*(?:을|를)?\s*"
    r"(?:정식\s*)?(?:출시|론칭|런칭)\s*(?:하였(?:습니다)?|했(?:습니다)?|완료)?[.!]?\s*$"
)
PRODUCT_KIND = re.compile(r"SaaS|소프트웨어|디지털\s*서비스|플랫폼|자율\s*주행\s*로봇|온라인\s*게임|모바일\s*앱", re.I)
FUTURE_OR_HYPOTHETICAL = re.compile(r"검토|예정|계획|가정|예시|(?:출시|계약|서비스)\s*(?:취소|철회|중단|연기)")

SALE_NOTICE = re.compile(r"단일\s*판매\s*[ㆍ·/\-]?\s*공급\s*계약(?:의)?\s*체결")
CONTRACT_PARTY = re.compile(r"계약\s*상대방\s*[:：]\s*[^ㆍ·;]{2,70}")
CONTRACT_TERMS = re.compile(r"계약\s*(?:금액|기간)\s*[:：]\s*\d")
SOFTWARE_WORK = re.compile(
    r"(?:소프트웨어|전산|정보\s*시스템|IT\s*시스템|클라우드)[^ㆍ·;。]{0,33}"
    r"(?:유지\s*(?:보수|관리)|공급|통합\s*운영|구축|개발\s*용역)", re.I
)
PUBLIC_COUNTERPART = re.compile(r"(?:정부|시청|도청|구청|공공기관)[가-힣\s]{0,14}(?:센터|기관|청|본부)")
NOTICE_DATE = re.compile(r"(?<!\d)(?P<year>20\d{2})\s*\.\s*\d{1,2}\s*\.\s*\d{1,2}\s*(?:\[정정\])?\s*단일")

OPERATES_ONLINE_CHANNEL = re.compile(
    r"(?:당사|당회사|우리\s*회사|본\s*회사)(?:는|가)"
    r"[^.!?;]{0,65}(?:홈페이지|웹사이트|모바일\s*앱|온라인\s*(?:몰|채널|플랫폼))"
    r"[^.!?;]{0,45}(?:을|를)\s*통해"
    r"[^.!?;]{0,100}(?:서비스|예약|판매|주문)\s*(?:를|을)?\s*"
    r"(?:실시\s*중|운영\s*중|제공\s*중|운영하[고는]|제공하[고는])"
)
CUSTOMER_CHANNEL_USE = re.compile(r"고객|소비자|상품|구매|예약|주문|패키지|예매")


def propose_v3(text: str, year: int, alias: str) -> Correction | None:
    earlier = propose_v2(text, year, alias)
    if earlier is not None:
        return earlier
    if NEGATED.search(text) or FORMER.search(text) or HARD_NOISE.search(text):
        return None

    # These three forms carry their own timing or operational evidence.
    if SALE_NOTICE.search(text) and SOFTWARE_WORK.search(text):
        notice = NOTICE_DATE.search(text)
        if notice and int(notice.group("year")) == year and CONTRACT_PARTY.search(text) and CONTRACT_TERMS.search(text):
            return Correction("include_filed_customer_software_contract", 1, 1, 1)
        if PUBLIC_COUNTERPART.search(text) and any(int(long) == year for long, _ in YEAR.findall(text) if long):
            return Correction("include_dated_public_customer_it_service_contract", 1, 1, 1)

    if OPERATES_ONLINE_CHANNEL.search(text) and CUSTOMER_CHANNEL_USE.search(text):
        return Correction("include_current_online_customer_channel", 1, 1, 1)

    if NAMED_LAUNCH.search(text) and PRODUCT_KIND.search(text) and DIGITAL.search(text):
        if FUTURE_OR_HYPOTHETICAL.search(text):
            return None
        party = THIRD_PARTY.search(text, 0, min(len(text), 105))
        if party and company_alias(party.group("actor")) != alias:
            return None
        dates = {int(long) if long else 2000 + int(short) for long, short in YEAR.findall(text)}
        if not dates or dates == {year}:
            return Correction("include_completed_named_digital_product_launch", 1, 1, 1)
    return None

# Additional corrections introduced in v4

VERSION = "bmodd_paper_definition_targeted_corrections_v4"

CLAUSE_BOUNDARY = re.compile(r"(?<=[다요음함])\.(?=\s|[가-힣(])|[;\n]+|(?<=으며)\s+(?=자체\s*개발|당사는|당사가)")
OWN_FIRM = re.compile(r"(?:당\s*사|당\s*회사|자\s*사|본\s*회사|연결\s*회사)(?:는|가|에서)")
OWN_DEVELOPMENT = re.compile(r"자체\s*(?:개발|제작)\s*(?:한|하여|해서)")
OTHER_FIRM = re.compile(r"(?:빅테크\s*기업(?:들)?|타\s*기업(?:들)?|경쟁사|정부)(?:은|는|이|가)(?=\s)")

OFFERING_OBJECT = re.compile(
    r"소프트웨어|디지털\s*보드|(?:실시간\s*영상\s*관제|머신\s*러닝|음성\s*AI|전자\s*계약|"
    r"스마트\s*팩토리|블록\s*체인|빅데이터|클라우드|웹툰|콘텐츠|스마트\s*팜)"
    r"[^.!?;]{0,35}(?:솔루션|서비스|플랫폼|시스템|장비|자동화장치|분석)", re.I
)
OFFERING_ACTION = re.compile(
    r"(?:공급|납품|판매|제공)\s*(?:하고\s*(?:있|있으며|있다)|하였|했|합니다|한다|해\s*오고)"
)
CUSTOMER_ACTIVITY = re.compile(
    r"고객\s*(?:요구|요청)|고객의\s*(?:요구|요청)|고객\s*맞춤|연동\s*고객|수주\s*(?:하여|했|하였)|"
    r"납품\s*중|OEM\s*생산|다양한\s*산업에\s*걸쳐|외부\s*(?:고객|기업)|(?:고객|업체|기업)\s*(?:에게|에\s+공급)"
)
EXPANDED_OFFERING = re.compile(r"(?:서비스|솔루션)까지\s*(?:확대|확장)\s*(?:공급|제공)\s*하고\s*있")
CONTENT_CHANNEL = re.compile(r"(?:웹툰|콘텐츠|여행|교육)\s*플랫폼[^.!?;]{0,70}(?:서비스)?\s*(?:를|을)?\s*운영\s*하고\s*있")
ACTIVE_ORDER_CHANNEL = re.compile(
    r"현재\s*운영\s*중인\s*(?:키오스크|테이블\s*오더)[^.!?;]{0,100}(?:주문|결제)[^.!?;]{0,50}(?:수령|메뉴|결제)"
)
YEAR_NUMBER = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")

TECH_NAME_COLLISION = re.compile(r"(?:산업용\s*)?마스크\s*AI(?=와|과|를|을|\s|$)", re.I)
BIOMEDICAL_TERMS = re.compile(r"신약|항체|치료제|파이프라인|SAMiRNA|RNAi|mRNA", re.I)
BIOMEDICAL_PLATFORM = re.compile(r"플랫폼\s*(?:기술|및)|(?:SAMiRNA|RNAi|mRNA)\s*플랫폼", re.I)
GOVERNANCE_LIST = re.compile(r"위원회|이사회|심의\s*[·ㆍ,]?\s*의결")
MANDATE_ONLY = re.compile(r"의결\s*사항|부의한\s*사항|승인에\s*관한\s*사항|심의\s*대상")
SYSTEM_ITEM = re.compile(r"(?:위험\s*관리|리스크\s*관리)\s*정보\s*시스템\s*도입")
SYSTEM_ACTUALLY_DEPLOYED = re.compile(r"(?:도입|구축|운영)\s*(?:완료|했|하였|하고\s*있|하였다|중)")
MONITORED_OWN_SITE = re.compile(
    r"(?:이러한|당사|자사)\s*사업장[^.!?;]{0,160}(?:TMS|Tele[- ]Monitoring)[^.!?;]{0,85}"
    r"구축\s*(?:하여|했고|하였고)[^.!?;]{0,90}실시간[^.!?;]{0,65}사업장(?:의)?\s*환경\s*정보"
    r"[^.!?;]{0,55}공유\s*하고\s*있", re.I
)


def own_customer_action(clause: str, alias: str) -> bool:
    if NEGATED.search(clause) or FORMER.search(clause) or OTHER_FIRM.search(clause):
        return False
    other = THIRD_PARTY.search(clause, 0, min(len(clause), 105))
    if other and company_alias(other.group("actor")) not in {alias, *TECH_ACTORS}:
        # A customer as the subject of a relative clause can still be the
        # recipient of the focal firm's delivery.
        if not ACTOR_IS_CUSTOMER_RELATIVE.search(clause[other.end():]):
            return False
    if (OWN_FIRM.search(clause) and CONTENT_CHANNEL.search(clause)) or ACTIVE_ORDER_CHANNEL.search(clause):
        return True
    action = OFFERING_ACTION.search(clause)
    if not action:
        return False
    scope = clause[max(0, action.start() - 135):action.end()]
    if not OFFERING_OBJECT.search(scope):
        return False
    if EXPANDED_OFFERING.search(scope) or OWN_DEVELOPMENT.search(scope):
        return True
    return bool(CUSTOMER_ACTIVITY.search(scope) and (
        OWN_FIRM.search(clause) or re.search(r"수주\s*하여|연동\s*고객|고객\s*맞춤", scope)
    ))


def propose_v4(text: str, year: int, alias: str) -> Correction | None:
    earlier = propose_v3(text, year, alias)
    if earlier is not None:
        return earlier
    if TECH_NAME_COLLISION.search(text) and not DIGITAL.search(TECH_NAME_COLLISION.sub("마스크", text)):
        return Correction("exclude_ai_product_name_without_digital_technology", 0, 0, 0)
    if BIOMEDICAL_PLATFORM.search(text) and BIOMEDICAL_TERMS.search(text) and not DIGITAL.search(text):
        return Correction("exclude_biomedical_platform_without_digital_technology", 0, 0, 0)
    if (SYSTEM_ITEM.search(text) and GOVERNANCE_LIST.search(text) and MANDATE_ONLY.search(text)
            and not SYSTEM_ACTUALLY_DEPLOYED.search(text)):
        return Correction("exclude_system_item_in_governance_mandate", 1, 0, 0)
    if MONITORED_OWN_SITE.search(text) and not NEGATED.search(text):
        return Correction("include_operational_environmental_monitoring", 1, 1, 0)

    # Accept a concrete own action when independent actions in neighboring
    # clauses have been separated. Nearby text never supplies missing action.
    clauses = CLAUSE_BOUNDARY.split(text)
    for clause in clauses:
        years = {int(v.group()) for v in YEAR_NUMBER.finditer(clause)}
        if years and max(years) > year:
            continue
        if years and max(years) < year and not CONTINUING.search(clause):
            continue
        if own_customer_action(clause, alias):
            return Correction("include_linked_focal_customer_action", 1, 1, 1)
    if (OTHER_FIRM.search(text) and not OWN_FIRM.search(text) and DIGITAL.search(text)
            and OFFERING_ACTION.search(text) and len(clauses) == 1):
        return Correction("exclude_explicit_third_party_digital_offer", 1, 0, 0)
    return None

# Public interface

def classify_sentence(text: str, report_year: int, company: str) -> dict[str, int | str]:
    """Return v4 flags, the final label, and the reason for an applied change."""
    original = classify_sentence_v4(text, report_year, company)
    before = (
        int(original["digital_sentence_v2"]),
        int(original["substantive_digital_sentence_v2"]),
        int(original["bmi_sentence_v2"]),
    )
    correction = propose_v4(text, report_year, company_alias(company))
    flags = before
    reason = ""
    if correction and (correction.reason != "exclude_third_party_activity" or before[1]):
        flags = correction[1:]
        if flags != before:
            reason = correction.reason

    digital, substantive, bmodd = flags
    return {
        "label": label(substantive, bmodd),
        "digital": digital,
        "substantive": substantive,
        "bmodd": bmodd,
        "nonbmodd": substantive - bmodd,
        "correction_reason": reason,
    }


def classify_report(text: str, report_year: int, company: str) -> dict[str, int | float | str | None]:
    """Split, deduplicate, and classify a report already extracted as text."""
    seen: set[str] = set()
    digital = substantive = bmodd = 0
    for sentence in split_korean_sentences(text):
        key = "".join(sentence.lower().split())
        if not key or key in seen:
            continue
        seen.add(key)
        result = classify_sentence(sentence, report_year, company)
        digital += result["digital"]
        substantive += result["substantive"]
        bmodd += result["bmodd"]

    total = len(seen)
    nonbmodd = substantive - bmodd
    return {
        "company": company,
        "report_year": report_year,
        "valid_sentences": total,
        "digital_sentences": digital,
        "substantive_digital_sentences": substantive,
        "BMODD": bmodd,
        "NonBMODD": nonbmodd,
        "BMODD_per_1000": 1000 * bmodd / total if total else None,
        "NonBMODD_per_1000": 1000 * nonbmodd / total if total else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="mode", required=True)

    sentences = subcommands.add_parser("sentences", help="Classify sentences from a UTF-8 CSV")
    sentences.add_argument("input", type=Path)
    sentences.add_argument("output", type=Path)

    report = subcommands.add_parser("report", help="Summarize one report already extracted as UTF-8 text")
    report.add_argument("input", type=Path)
    report.add_argument("--year", type=int, required=True)
    report.add_argument("--company", required=True)
    args = parser.parse_args()

    if args.mode == "report":
        totals = classify_report(args.input.read_text(encoding="utf-8-sig"), args.year, args.company)
        print(json.dumps(totals, ensure_ascii=True, indent=2))
        return

    if args.input.resolve() == args.output.resolve():
        parser.error("Use a different path for the output CSV.")

    input_columns = ("text", "year", "company")
    output_columns = ("label", "digital", "substantive", "bmodd", "nonbmodd", "correction_reason")
    with args.input.open(encoding="utf-8-sig", newline="") as infile:
        reader = csv.DictReader(infile)
        if reader.fieldnames is None or not set(input_columns).issubset(reader.fieldnames):
            parser.error("The input CSV must contain text, year, and company columns.")
        if set(output_columns).intersection(reader.fieldnames):
            parser.error("The input CSV already contains classifier output columns.")
        with args.output.open("x", encoding="utf-8-sig", newline="") as outfile:
            writer = csv.DictWriter(outfile, fieldnames=[*reader.fieldnames, *output_columns])
            writer.writeheader()
            for row in reader:
                try:
                    result = classify_sentence(row["text"], int(row["year"]), row["company"])
                except (TypeError, ValueError) as error:
                    parser.error(f"Invalid input near CSV line {reader.line_num}: {error}")
                writer.writerow({**row, **result})


if __name__ == "__main__":
    main()
