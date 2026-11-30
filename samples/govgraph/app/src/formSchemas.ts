import type { WorkspaceDomain } from "./domain";

/** 창구 입력 항목. 키 이름은 코어 `forms.rs` 의 키와 같아야 합니다.
 *  도메인별 화면 라벨·안내만 바꾸고 5-Gate 백엔드 검증 키는 그대로 유지합니다. */
export type FieldKind = "text" | "birth" | "money" | "count" | "date" | "choice" | "account" | "tel" | "long";
export type CategoryKey = "welfare" | "subsidy" | "permit" | "cert" | "grievance";

export interface Field {
  key: string;
  label: string;
  kind: FieldKind;
  options?: string[];
  max?: number;
  hint?: string;
  optional?: boolean;
}

export interface CategorySchema {
  key: CategoryKey;
  label: string;
  /** 처음 화면의 한 줄 설명 */
  blurb: string;
  fields: Field[];
  /** 서명이 필요한 항목 */
  sign: boolean;
  /** 금융·자료 조회 동의가 필요한 항목 */
  consent: boolean;
}

const person = (label: string, birthLabel = "생년월일 앞 6자리"): Field[] => [
  { key: "applicant_name", label: `${label} 성함`, kind: "text", max: 20 },
  { key: "applicant_birth", label: birthLabel, kind: "birth" },
];

export const SCHEMAS: CategorySchema[] = [
  {
    key: "welfare",
    label: "복지 지원",
    blurb: "청년월세 지원을 신청합니다",
    fields: [
      ...person("신청인"),
      { key: "applied_rent", label: "신청 월세 (원)", kind: "money" },
      { key: "handwritten_account", label: "입금받을 계좌", kind: "account", hint: "숫자와 하이픈" },
    ],
    sign: true,
    consent: true,
  },
  {
    key: "subsidy",
    label: "지원금 정산",
    blurb: "보조사업 사용 내역을 정산합니다",
    fields: [
      ...person("대표자"),
      { key: "org_name", label: "단체명", kind: "text", max: 40 },
      { key: "program", label: "사업명", kind: "text", max: 40 },
      { key: "claimed_total", label: "정산 금액 (원)", kind: "money" },
    ],
    sign: false,
    consent: false,
  },
  {
    key: "permit",
    label: "허가 · 신고",
    blurb: "영업신고를 합니다",
    fields: [
      ...person("신고인"),
      { key: "business_name", label: "상호", kind: "text", max: 40 },
      { key: "business_type", label: "업종", kind: "choice", options: ["일반음식점", "휴게음식점", "제과점", "기타"] },
      { key: "address", label: "영업장 주소", kind: "text", max: 80 },
      { key: "area_m2", label: "면적 (㎡)", kind: "count" },
    ],
    sign: false,
    consent: false,
  },
  {
    key: "cert",
    label: "증명 · 대리",
    blurb: "위임장으로 대리 발급을 받습니다",
    fields: [
      ...person("대리인"),
      { key: "principal_name", label: "위임자 성함", kind: "text", max: 20 },
      { key: "principal_birth", label: "위임자 생년월일 앞 6자리", kind: "birth" },
      { key: "relation", label: "위임자와의 관계", kind: "choice", options: ["배우자", "자녀", "부모", "형제자매", "기타"] },
      { key: "document", label: "발급 종류", kind: "choice", options: ["인감증명서", "기타 증명서"] },
      { key: "purpose", label: "용도", kind: "text", max: 40 },
      { key: "poa_date", label: "위임장 작성일", kind: "date" },
    ],
    sign: true,
    consent: false,
  },
  {
    key: "grievance",
    label: "고충민원",
    blurb: "불편한 점을 담당 부서에 전합니다",
    fields: [
      ...person("민원인"),
      { key: "contact", label: "연락처", kind: "tel", optional: true, hint: "예: 010-1234-5678" },
      { key: "body", label: "내용 (10자 이상)", kind: "long", max: 4000 },
    ],
    sign: false,
    consent: false,
  },
];

const DOMAIN_SCHEMAS: Record<WorkspaceDomain, CategorySchema[]> = {
  civil: SCHEMAS,
  education: [
    {
      key: "welfare",
      label: "시험 · 장학 심사",
      blurb: "시험 문제지·OMR 답안 확인 및 장학 지원을 신청합니다",
      fields: [
        ...person("학생"),
        { key: "applied_rent", label: "시험 득점 / 신청 금액", kind: "money" },
        { key: "handwritten_account", label: "학번 · 수험번호 (또는 계좌)", kind: "account", hint: "예: 2026-0301" },
      ],
      sign: true,
      consent: true,
    },
    {
      key: "subsidy",
      label: "활동비 · 교재 정산",
      blurb: "동아리·교육활동비 영수증을 정산합니다",
      fields: [
        ...person("교사·대표자"),
        { key: "org_name", label: "학교 · 동아리명", kind: "text", max: 40 },
        { key: "program", label: "교과 · 활동명", kind: "text", max: 40 },
        { key: "claimed_total", label: "정산 금액 (원)", kind: "money" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "permit",
      label: "출결 · 체험학습 신고",
      blurb: "교외체험학습 및 출결 인정을 신청합니다",
      fields: [
        ...person("학생"),
        { key: "business_name", label: "학반 / 과정명", kind: "text", max: 40 },
        { key: "business_type", label: "출결 · 학습 구분", kind: "choice", options: ["교외체험학습", "공결 · 병결", "봉사활동", "기타"] },
        { key: "address", label: "체험학습 장소", kind: "text", max: 80 },
        { key: "area_m2", label: "신청 일수", kind: "count" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "cert",
      label: "성적 · 학생부 위임",
      blurb: "성적표·생활기록부 대리 발급을 신청합니다",
      fields: [
        ...person("수령인(학부모·학생)"),
        { key: "principal_name", label: "학생 성함", kind: "text", max: 20 },
        { key: "principal_birth", label: "학생 생년월일 앞 6자리", kind: "birth" },
        { key: "relation", label: "관계", kind: "choice", options: ["부모", "자녀", "배우자", "형제자매", "기타"] },
        { key: "document", label: "발급 서류", kind: "choice", options: ["성적증명서", "생활기록부", "기타 증명서"] },
        { key: "purpose", label: "제출처 / 용도", kind: "text", max: 40 },
        { key: "poa_date", label: "위임장 작성일", kind: "date" },
      ],
      sign: true,
      consent: false,
    },
    {
      key: "grievance",
      label: "채점 이의 · 학사 상담",
      blurb: "시험 문항 이의신청이나 학사 문의를 담당 교사에게 전합니다",
      fields: [
        ...person("학생·학부모"),
        { key: "contact", label: "연락처", kind: "tel", optional: true, hint: "예: 010-1234-5678" },
        { key: "body", label: "문항 번호 · 이의 내용 (10자 이상)", kind: "long", max: 4000 },
      ],
      sign: false,
      consent: false,
    },
  ],
  healthcare: [
    {
      key: "welfare",
      label: "실손 · 의료비 청구",
      blurb: "진단서·영수증으로 의료비 지원을 청구합니다",
      fields: [
        ...person("환자·청구인"),
        { key: "applied_rent", label: "청구 진료비 (원)", kind: "money" },
        { key: "handwritten_account", label: "보험금 입금 계좌", kind: "account", hint: "숫자와 하이픈" },
      ],
      sign: true,
      consent: true,
    },
    {
      key: "subsidy",
      label: "약제 · 처치비 정산",
      blurb: "병원·약국 영수증 내역을 정산합니다",
      fields: [
        ...person("청구인"),
        { key: "org_name", label: "의료기관명", kind: "text", max: 40 },
        { key: "program", label: "진료과 · 상병명", kind: "text", max: 40 },
        { key: "claimed_total", label: "영수증 합계 (원)", kind: "money" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "permit",
      label: "입퇴원 · 요양 확인",
      blurb: "진료 및 요양기관 확인서를 등록합니다",
      fields: [
        ...person("환자"),
        { key: "business_name", label: "요양기관명", kind: "text", max: 40 },
        { key: "business_type", label: "진료 구분", kind: "choice", options: ["입원 · 통원", "기타"] },
        { key: "address", label: "기관 소재지", kind: "text", max: 80 },
        { key: "area_m2", label: "입원·통원 일수", kind: "count" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "cert",
      label: "의무기록 대리 발급",
      blurb: "가족 위임장으로 진단서·사본을 발급받습니다",
      fields: [
        ...person("대리인"),
        { key: "principal_name", label: "환자 성함", kind: "text", max: 20 },
        { key: "principal_birth", label: "환자 생년월일 앞 6자리", kind: "birth" },
        { key: "relation", label: "환자와의 관계", kind: "choice", options: ["배우자", "자녀", "부모", "형제자매", "기타"] },
        { key: "document", label: "발급 서류", kind: "choice", options: ["진단서 · 의무기록", "인감증명서", "기타 증명서"] },
        { key: "purpose", label: "제출처 / 용도", kind: "text", max: 40 },
        { key: "poa_date", label: "동의·위임 작성일", kind: "date" },
      ],
      sign: true,
      consent: false,
    },
    {
      key: "grievance",
      label: "심사 이의 · 재청구",
      blurb: "지급 제외·감액 결과에 대한 재심사를 요청합니다",
      fields: [
        ...person("청구인"),
        { key: "contact", label: "연락처", kind: "tel", optional: true, hint: "예: 010-1234-5678" },
        { key: "body", label: "재심사 사유 (10자 이상)", kind: "long", max: 4000 },
      ],
      sign: false,
      consent: false,
    },
  ],
  enterprise: [
    {
      key: "welfare",
      label: "복지 · 임차비 청구",
      blurb: "사택·임차비 및 임직원 복지비를 청구합니다",
      fields: [
        ...person("임직원"),
        { key: "applied_rent", label: "청구 금액 (원)", kind: "money" },
        { key: "handwritten_account", label: "지급 계좌번호", kind: "account", hint: "숫자와 하이픈" },
      ],
      sign: true,
      consent: true,
    },
    {
      key: "subsidy",
      label: "세금계산서 · 경비 정산",
      blurb: "세금계산서·견적서·법인카드 전표를 정산합니다",
      fields: [
        ...person("담당자"),
        { key: "org_name", label: "거래처 · 법인명", kind: "text", max: 40 },
        { key: "program", label: "계약 · 프로젝트명", kind: "text", max: 40 },
        { key: "claimed_total", label: "공급가 합계 (원)", kind: "money" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "permit",
      label: "거래처 · 입찰 등록",
      blurb: "신규 협력사 등록 및 사업장 요건을 확인합니다",
      fields: [
        ...person("대표자·담당자"),
        { key: "business_name", label: "상호 · 법인명", kind: "text", max: 40 },
        { key: "business_type", label: "업태", kind: "choice", options: ["제조 · 공급", "용역 · 컨설팅", "일반음식점", "휴게음식점", "제과점", "기타"] },
        { key: "address", label: "사업장 주소", kind: "text", max: 80 },
        { key: "area_m2", label: "사업장 면적 (㎡)", kind: "count" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "cert",
      label: "법인인감 · 계약 위임",
      blurb: "위임장으로 계약 체결 및 법인 증명을 확인합니다",
      fields: [
        ...person("수임인(대리인)"),
        { key: "principal_name", label: "위임자 성함", kind: "text", max: 20 },
        { key: "principal_birth", label: "위임자 생년월일 앞 6자리", kind: "birth" },
        { key: "relation", label: "소속 · 관계", kind: "choice", options: ["배우자", "자녀", "부모", "형제자매", "기타"] },
        { key: "document", label: "위임 서류", kind: "choice", options: ["법인인감증명서", "인감증명서", "기타 증명서"] },
        { key: "purpose", label: "계약건명 · 용도", kind: "text", max: 40 },
        { key: "poa_date", label: "위임장 작성일", kind: "date" },
      ],
      sign: true,
      consent: false,
    },
    {
      key: "grievance",
      label: "거래 · 컴플라이언스 민원",
      blurb: "검수·대금 이의 또는 내부 감사 제보를 접수합니다",
      fields: [
        ...person("신고인"),
        { key: "contact", label: "연락처", kind: "tel", optional: true, hint: "예: 010-1234-5678" },
        { key: "body", label: "내용 (10자 이상)", kind: "long", max: 4000 },
      ],
      sign: false,
      consent: false,
    },
  ],
  legal: [
    {
      key: "welfare",
      label: "소송구조 · 법률지원",
      blurb: "법률구조 지원 및 인지·송달료 청구를 신청합니다",
      fields: [
        ...person("신청인"),
        { key: "applied_rent", label: "청구 소송비용 (원)", kind: "money" },
        { key: "handwritten_account", label: "입금 계좌번호", kind: "account", hint: "숫자와 하이픈" },
      ],
      sign: true,
      consent: true,
    },
    {
      key: "subsidy",
      label: "화해 · 손해배상 정산",
      blurb: "합의금·계약 이행금액 및 수임료 정산을 심사합니다",
      fields: [
        ...person("의뢰인"),
        { key: "org_name", label: "상대방 · 법무법인", kind: "text", max: 40 },
        { key: "program", label: "사건번호 · 사건명", kind: "text", max: 40 },
        { key: "claimed_total", label: "청구 · 합의 금액", kind: "money" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "permit",
      label: "계약 검토 · 인허가",
      blurb: "계약서 효력·영업허가·등기 요건을 등록합니다",
      fields: [
        ...person("당사자"),
        { key: "business_name", label: "계약 상대방 · 상호", kind: "text", max: 40 },
        { key: "business_type", label: "계약 구분", kind: "choice", options: ["매매 · 공급", "용역 · 위임", "임대차", "기타"] },
        { key: "address", label: "소재지 · 관할 주소", kind: "text", max: 80 },
        { key: "area_m2", label: "목적물 면적 (㎡)", kind: "count" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "cert",
      label: "소송위임 · 공증 발급",
      blurb: "소송위임장과 인감증명으로 대리 자격을 확인합니다",
      fields: [
        ...person("수임인(변호사·대리인)"),
        { key: "principal_name", label: "위임자 성함", kind: "text", max: 20 },
        { key: "principal_birth", label: "위임자 생년월일 앞 6자리", kind: "birth" },
        { key: "relation", label: "소속 · 관계", kind: "choice", options: ["배우자", "자녀", "부모", "형제자매", "기타"] },
        { key: "document", label: "위임 서류", kind: "choice", options: ["인감증명서", "공증정서", "기타 증명서"] },
        { key: "purpose", label: "사건번호 · 용도", kind: "text", max: 40 },
        { key: "poa_date", label: "위임장 작성일", kind: "date" },
      ],
      sign: true,
      consent: false,
    },
    {
      key: "grievance",
      label: "법률 이의 · 분쟁 조정",
      blurb: "계약 위반·조정 신청 및 이의 제기를 접수합니다",
      fields: [
        ...person("신청인"),
        { key: "contact", label: "연락처", kind: "tel", optional: true, hint: "예: 010-1234-5678" },
        { key: "body", label: "이의 내용 (10자 이상)", kind: "long", max: 4000 },
      ],
      sign: false,
      consent: false,
    },
  ],
  logistics: [
    {
      key: "welfare",
      label: "운임 · 보관료 지원",
      blurb: "물류 바우처·운송보관료 지원금을 신청합니다",
      fields: [
        ...person("화주 · 담당자"),
        { key: "applied_rent", label: "신청 운임 · 보관료", kind: "money" },
        { key: "handwritten_account", label: "지급 계좌번호", kind: "account", hint: "숫자와 하이픈" },
      ],
      sign: true,
      consent: true,
    },
    {
      key: "subsidy",
      label: "관세 · 운송비 정산",
      blurb: "수입관세·운송장·B/L 합계 금액을 정산합니다",
      fields: [
        ...person("수입자 · 화주"),
        { key: "org_name", label: "송하인 · 포워더", kind: "text", max: 40 },
        { key: "program", label: "B/L · AWB · HS번호", kind: "text", max: 40 },
        { key: "claimed_total", label: "과세가격 · 운임 합계", kind: "money" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "permit",
      label: "보세창고 · 통관 신고",
      blurb: "보세창고 면적·품목 및 수출입 통관을 신고합니다",
      fields: [
        ...person("신고인(관세사)"),
        { key: "business_name", label: "보세구역 · 상호", kind: "text", max: 40 },
        { key: "business_type", label: "운송 형태", kind: "choice", options: ["해상 FCL/LCL", "항공 특송", "육상 복합", "기타"] },
        { key: "address", label: "장치장 · 보세창고 주소", kind: "text", max: 80 },
        { key: "area_m2", label: "보관 면적 (㎡)", kind: "count" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "cert",
      label: "통관위임 · 원산지 발급",
      blurb: "통관위임장과 원산지증명 대리 발급을 확인합니다",
      fields: [
        ...person("수임인(관세사)"),
        { key: "principal_name", label: "위임 화주 성함", kind: "text", max: 20 },
        { key: "principal_birth", label: "위임자 생년월일 앞 6자리", kind: "birth" },
        { key: "relation", label: "관계", kind: "choice", options: ["배우자", "자녀", "부모", "형제자매", "기타"] },
        { key: "document", label: "발급 서류", kind: "choice", options: ["원산지증명서", "인감증명서", "기타 증명서"] },
        { key: "purpose", label: "선적건명 · 목적지", kind: "text", max: 40 },
        { key: "poa_date", label: "위임장 작성일", kind: "date" },
      ],
      sign: true,
      consent: false,
    },
    {
      key: "grievance",
      label: "화물사고 · 통관 이의",
      blurb: "화물 파손·오배송 또는 관세 경정 이의를 접수합니다",
      fields: [
        ...person("신고인"),
        { key: "contact", label: "연락처", kind: "tel", optional: true, hint: "예: 010-1234-5678" },
        { key: "body", label: "사고·이의 내용 (10자 이상)", kind: "long", max: 4000 },
      ],
      sign: false,
      consent: false,
    },
  ],
  finance: [
    {
      key: "welfare",
      label: "정책자금 · 여신 신청",
      blurb: "서민금융·주택임차자금·신규 여신을 신청합니다",
      fields: [
        ...person("차주(신청인)"),
        { key: "applied_rent", label: "신청 여신 한도 · 금액", kind: "money" },
        { key: "handwritten_account", label: "입금 계좌번호", kind: "account", hint: "숫자와 하이픈" },
      ],
      sign: true,
      consent: true,
    },
    {
      key: "subsidy",
      label: "원리금 · 외환 정산",
      blurb: "송금·결제 전표 및 재무제표 정산 합계를 대조합니다",
      fields: [
        ...person("거래 고객"),
        { key: "org_name", label: "수취기관 · 법인명", kind: "text", max: 40 },
        { key: "program", label: "거래 · 계좌참조번호", kind: "text", max: 40 },
        { key: "claimed_total", label: "송금 · 정산 합계", kind: "money" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "permit",
      label: "가맹점 · 담보물 등록",
      blurb: "신규 여신 사업장·담보물건 및 업태를 심사합니다",
      fields: [
        ...person("소유자 · 대표자"),
        { key: "business_name", label: "상호 · 담보물명", kind: "text", max: 40 },
        { key: "business_type", label: "업태 · 담보종류", kind: "choice", options: ["일반금융 · 가맹", "부동산 담보", "설비 · 동산", "기타"] },
        { key: "address", label: "소재지 주소", kind: "text", max: 80 },
        { key: "area_m2", label: "담보 면적 (㎡)", kind: "count" },
      ],
      sign: false,
      consent: false,
    },
    {
      key: "cert",
      label: "잔액 · 금융거래 위임",
      blurb: "예금잔액·부채증명 대리 발급 위임을 확인합니다",
      fields: [
        ...person("대리인"),
        { key: "principal_name", label: "예금주 성함", kind: "text", max: 20 },
        { key: "principal_birth", label: "예금주 생년월일 앞 6자리", kind: "birth" },
        { key: "relation", label: "관계", kind: "choice", options: ["배우자", "자녀", "부모", "형제자매", "기타"] },
        { key: "document", label: "증명 서류", kind: "choice", options: ["예금잔액증명서", "부채증명서", "인감증명서"] },
        { key: "purpose", label: "제출처 · 용도", kind: "text", max: 40 },
        { key: "poa_date", label: "위임장 작성일", kind: "date" },
      ],
      sign: true,
      consent: false,
    },
    {
      key: "grievance",
      label: "금융분쟁 · 이의 민원",
      blurb: "금리인하요구·착오송금·금융 민원을 접수합니다",
      fields: [
        ...person("민원인"),
        { key: "contact", label: "연락처", kind: "tel", optional: true, hint: "예: 010-1234-5678" },
        { key: "body", label: "민원 내용 (10자 이상)", kind: "long", max: 4000 },
      ],
      sign: false,
      consent: false,
    },
  ],
};

export function schemasFor(domain: WorkspaceDomain = "civil"): CategorySchema[] {
  return DOMAIN_SCHEMAS[domain] ?? SCHEMAS;
}

export function schemaOf(key: CategoryKey, domain: WorkspaceDomain = "civil"): CategorySchema {
  const list = schemasFor(domain);
  const found = list.find((s) => s.key === key) ?? SCHEMAS.find((s) => s.key === key);
  if (!found) throw new Error(`알 수 없는 분류: ${key}`);
  return found;
}

/** 창구에서 고를 수 있는 소명. 차액이 있을 때만 보입니다. */
export const EXCUSES: { value: string; label: string }[] = [
  { value: "typo", label: "신청서 금액 · 점수를 잘못 적었습니다" },
  { value: "cash", label: "차액을 직접 정산 · 지급했습니다" },
  { value: "repair_receipt", label: "공제·조정 증빙(영수증 등)이 있습니다" },
  { value: "repair_no_receipt", label: "증빙 서류는 창구에 별도 제출하겠습니다" },
  { value: "free_text", label: "직접 적겠습니다" },
];
