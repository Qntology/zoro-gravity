//! 다분야 업무 도메인 모드: 행정·민원 · 교육·평가 · 의료·보험 · 기업·세무 · 법무·계약 · 물류·통관 · 금융·회계.
//!
//! 코어 5-Gate 심사 엔진([`crate::state_machine::Engine`])과 문서 판독([`crate::ai::document::DocumentReader`])은
//! 모든 도메인에서 같고, 역할·서식 이름·점검 항목·담당 부서·키오스크 안내 문구만 도메인 프로필([`DomainProfile`])이 정합니다.

use serde::{Deserialize, Serialize};

use crate::drafting::DEPARTMENTS;

/// `zorogravity` 창구 · 콘솔 운영 도메인
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceDomain {
    /// 기본: 지방자치단체 민원 · 행정 창구 (공무원 · 민원인)
    #[default]
    Civil,
    /// 교육 · 평가 (교사 · 학생/학부모 — 시험 문제지 · OMR 답안지 · 성적표 · 출결/체험학습)
    Education,
    /// 의료 · 실손보험 심사 (의료·보험심사자 · 환자/청구인 — 진단서 · 처방전 · 진료비 영수증)
    Healthcare,
    /// 기업 · 세무 계약 (담당자 · 거래처/임직원 — 세금계산서 · 견적서 · 발주서 · 계약서)
    Enterprise,
    /// 법무 · 송무 · 계약 검토 (변호사·법무담당자 · 의뢰인 — 소장 · 준비서면 · 합의서 · 위임장)
    Legal,
    /// 물류 · 수출입 통관 (관세사·물류담당자 · 화주/운송사 — 선하증권 · 수입신고서 · 운송장)
    Logistics,
    /// 금융 · 여신 · 회계 감사 (심사역·회계담당자 · 차주/예금주 — 여신심사서 · 재무제표 · 송금확인서)
    Finance,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkflowMeta {
    /// 코어 [`crate::case::Category`] 키 (`welfare`, `subsidy`, `permit`, `cert`, `grievance`)
    pub category_key: &'static str,
    pub label: &'static str,
    pub blurb: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct DepartmentMeta {
    pub name: &'static str,
    pub description: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct DomainProfile {
    pub domain: WorkspaceDomain,
    pub key: &'static str,
    pub label: &'static str,
    pub icon: &'static str,
    pub subtitle: &'static str,
    pub console_title: &'static str,
    pub kiosk_title: &'static str,
    pub reviewer_role: &'static str,
    pub reviewer_id_label: &'static str,
    pub reviewer_id_placeholder: &'static str,
    pub submitter_role: &'static str,
    pub basis_label: &'static str,
    pub kiosk_prompt: &'static str,
    pub workflows: [WorkflowMeta; 5],
    pub departments: Vec<DepartmentMeta>,
}

const EDU_DEPARTMENTS: [(&str, &str); 6] = [
    ("교무기획부", "시험 출제·성적 산출 및 학사 일정 관리"),
    ("평가관리실", "시험지·OMR 답안지 검수, 채점 이의 심사"),
    ("학생생활안전부", "출결·교외체험학습 및 안전 점검"),
    ("장학복지부", "장학금·교육활동비 정산 및 증빙 확인"),
    ("진로진학상담부", "학생부 정정, 진학 서류 발급 및 상담"),
    ("행정실", "제증명 발급, 학비 감면 및 교육행정"),
];

const HEALTH_DEPARTMENTS: [(&str, &str); 5] = [
    ("원무심사팀", "진료비 영수증·세부내역서 대조 및 수납"),
    ("보험청구과", "실손·단체보험 청구 요건 심사 및 지급"),
    ("의무기록실", "진단서·소견서·의무기록 사본 검증 발급"),
    ("약제심사팀", "처방전·조제 내역 및 비급여 항목 대조"),
    ("고객권익보호실", "진료·보험 이의 신청 및 민원 조정"),
];

const ENTERPRISE_DEPARTMENTS: [(&str, &str); 5] = [
    ("재무회계팀", "세금계산서·법인경비·전표 정산 및 지급"),
    ("구매조달팀", "견적서·발주서·입찰 및 거래처 등록 심사"),
    ("법무컴플라이언스팀", "계약서·위임장·특수관계 및 법인인감 검토"),
    ("인사총무팀", "임직원 복지비 청구 및 복무·증명 발급"),
    ("내부감사윤리실", "거래 이의·부정 청탁·컴플라이언스 민원"),
];

const LEGAL_DEPARTMENTS: [(&str, &str); 5] = [
    ("송무사건과", "소장·답변서·준비서면 및 기일·송달 관리"),
    ("계약법무팀", "계약서 검토·합의서·공증 및 특약 조항 확인"),
    ("공증등기실", "위임장·법인등기·인감 및 사실확인서 검증"),
    ("지식재산권팀", "특허·상표·저작권 등록 및 침해 이의 심사"),
    ("윤리징계위원회", "법률 이의·분쟁 조정 및 징계·감사 민원"),
];

const LOGISTICS_DEPARTMENTS: [(&str, &str); 5] = [
    ("수출입통관과", "수입·수출신고서 및 HS코드·관세액 대조"),
    ("선하운송팀", "선하증권(B/L)·항공화물운송장(AWB)·적하목록 검수"),
    ("보세창고검수팀", "보세구역 반출입·포장명세서·파손 클레임 확인"),
    ("검역원산지실", "원산지증명서·식물·위생검역 요건 확인"),
    ("운송클레임민원실", "운임 정산 이의·배송 지연·화물 사고 민원"),
];

const FINANCE_DEPARTMENTS: [(&str, &str); 5] = [
    ("여신심사부", "대출신청서·소득증빙·담보평가 및 한도 심사"),
    ("외환자금결제팀", "국내외 송금·신용장(L/C)·환율·수수료 정산"),
    ("계좌개설준법팀", "신규 계좌·금융실명·자금세탁(AML) 요건 확인"),
    ("재무공시증명실", "예금잔액증명·부채증명·감사보고서 대리 발급"),
    ("금융소비자보호실", "금융 분쟁·착오송금·보이스피싱 이의 민원"),
];

impl WorkspaceDomain {
    pub const ALL: [WorkspaceDomain; 7] = [
        WorkspaceDomain::Civil,
        WorkspaceDomain::Education,
        WorkspaceDomain::Healthcare,
        WorkspaceDomain::Enterprise,
        WorkspaceDomain::Legal,
        WorkspaceDomain::Logistics,
        WorkspaceDomain::Finance,
    ];

    pub fn key(self) -> &'static str {
        match self {
            WorkspaceDomain::Civil => "civil",
            WorkspaceDomain::Education => "education",
            WorkspaceDomain::Healthcare => "healthcare",
            WorkspaceDomain::Enterprise => "enterprise",
            WorkspaceDomain::Legal => "legal",
            WorkspaceDomain::Logistics => "logistics",
            WorkspaceDomain::Finance => "finance",
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        match key.trim().to_ascii_lowercase().as_str() {
            "civil" | "gov" | "officer" => Some(WorkspaceDomain::Civil),
            "education" | "edu" | "school" => Some(WorkspaceDomain::Education),
            "healthcare" | "medical" | "med" => Some(WorkspaceDomain::Healthcare),
            "enterprise" | "biz" | "corp" => Some(WorkspaceDomain::Enterprise),
            "legal" | "law" | "court" => Some(WorkspaceDomain::Legal),
            "logistics" | "customs" | "cargo" | "shipping" => Some(WorkspaceDomain::Logistics),
            "finance" | "fin" | "bank" => Some(WorkspaceDomain::Finance),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            WorkspaceDomain::Civil => "민원 · 행정",
            WorkspaceDomain::Education => "교육 · 시험",
            WorkspaceDomain::Healthcare => "의료 · 보험",
            WorkspaceDomain::Enterprise => "기업 · 세무",
            WorkspaceDomain::Legal => "법무 · 계약",
            WorkspaceDomain::Logistics => "물류 · 통관",
            WorkspaceDomain::Finance => "금융 · 회계",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            WorkspaceDomain::Civil => "🏛️",
            WorkspaceDomain::Education => "🎓",
            WorkspaceDomain::Healthcare => "🏥",
            WorkspaceDomain::Enterprise => "🏢",
            WorkspaceDomain::Legal => "⚖️",
            WorkspaceDomain::Logistics => "🚢",
            WorkspaceDomain::Finance => "🏦",
        }
    }

    pub fn departments(self) -> Vec<(&'static str, &'static str)> {
        match self {
            WorkspaceDomain::Civil => DEPARTMENTS.to_vec(),
            WorkspaceDomain::Education => EDU_DEPARTMENTS.to_vec(),
            WorkspaceDomain::Healthcare => HEALTH_DEPARTMENTS.to_vec(),
            WorkspaceDomain::Enterprise => ENTERPRISE_DEPARTMENTS.to_vec(),
            WorkspaceDomain::Legal => LEGAL_DEPARTMENTS.to_vec(),
            WorkspaceDomain::Logistics => LOGISTICS_DEPARTMENTS.to_vec(),
            WorkspaceDomain::Finance => FINANCE_DEPARTMENTS.to_vec(),
        }
    }

    pub fn profile(self) -> DomainProfile {
        let depts = self
            .departments()
            .into_iter()
            .map(|(name, description)| DepartmentMeta { name, description })
            .collect();
        match self {
            WorkspaceDomain::Civil => DomainProfile {
                domain: self,
                key: self.key(),
                label: self.label(),
                icon: self.icon(),
                subtitle: "지방자치단체 5대 법정 민원 심사 (공무원 · 민원인)",
                console_title: "zorogravity 심사 콘솔",
                kiosk_title: "스마트 민원 창구",
                reviewer_role: "공무원",
                reviewer_id_label: "담당자 사번",
                reviewer_id_placeholder: "예: A-1024",
                submitter_role: "민원인",
                basis_label: "법령 근거",
                kiosk_prompt: "민원 서류나 신분증을 스캐너에 넣어 주세요",
                workflows: [
                    WorkflowMeta { category_key: "welfare", label: "복지 지원", blurb: "청년월세 지원을 신청합니다" },
                    WorkflowMeta { category_key: "subsidy", label: "지원금 정산", blurb: "보조사업 사용 내역을 정산합니다" },
                    WorkflowMeta { category_key: "permit", label: "허가 · 신고", blurb: "영업신고를 합니다" },
                    WorkflowMeta { category_key: "cert", label: "증명 · 대리", blurb: "위임장으로 대리 발급을 받습니다" },
                    WorkflowMeta { category_key: "grievance", label: "고충민원", blurb: "불편한 점을 담당 부서에 전합니다" },
                ],
                departments: depts,
            },
            WorkspaceDomain::Education => DomainProfile {
                domain: self,
                key: self.key(),
                label: self.label(),
                icon: self.icon(),
                subtitle: "시험 문제지 · 답안지 채점 · 학사 민원 (교사 · 학생)",
                console_title: "zorogravity 교사 평가·학사 콘솔",
                kiosk_title: "스마트 교무 · 시험 제출 창구",
                reviewer_role: "교사",
                reviewer_id_label: "교원 번호",
                reviewer_id_placeholder: "예: T-2041",
                submitter_role: "학생 · 학부모",
                basis_label: "학칙 · 평가 규정",
                kiosk_prompt: "시험 문제지, OMR 답안지, 성적표 또는 학생증을 스캐너에 넣어 주세요",
                workflows: [
                    WorkflowMeta { category_key: "welfare", label: "시험 · 장학 심사", blurb: "시험 문제지·성적 확인 및 장학 지원을 신청합니다" },
                    WorkflowMeta { category_key: "subsidy", label: "활동비 · 교재 정산", blurb: "동아리·교육활동비 영수증을 정산합니다" },
                    WorkflowMeta { category_key: "permit", label: "출결 · 체험학습 신고", blurb: "교외체험학습 및 출결 인정을 신청합니다" },
                    WorkflowMeta { category_key: "cert", label: "성적 · 학생부 위임", blurb: "성적증명서·생활기록부 대리 발급을 신청합니다" },
                    WorkflowMeta { category_key: "grievance", label: "채점 이의 · 상담", blurb: "시험 문항 이의신청이나 학사 문의를 접수합니다" },
                ],
                departments: depts,
            },
            WorkspaceDomain::Healthcare => DomainProfile {
                domain: self,
                key: self.key(),
                label: self.label(),
                icon: self.icon(),
                subtitle: "진단서 · 처방전 · 진료비 영수증 및 보험 심사 (심사자 · 환자)",
                console_title: "zorogravity 의료·보험 심사 콘솔",
                kiosk_title: "스마트 원무 · 보험 청구 창구",
                reviewer_role: "의료·보험심사자",
                reviewer_id_label: "심사자 사번",
                reviewer_id_placeholder: "예: M-3012",
                submitter_role: "환자 · 청구인",
                basis_label: "약관 · 급여 심사 기준",
                kiosk_prompt: "진단서, 처방전, 진료비 영수증 또는 신분증을 스캐너에 넣어 주세요",
                workflows: [
                    WorkflowMeta { category_key: "welfare", label: "실손 · 의료비 청구", blurb: "진단서와 진료비 내역으로 의료비를 청구합니다" },
                    WorkflowMeta { category_key: "subsidy", label: "약제 · 처치비 정산", blurb: "병원·약국 영수증 합계와 급여 내역을 정산합니다" },
                    WorkflowMeta { category_key: "permit", label: "요양기관 · 입퇴원 확인", blurb: "진료·시설 확인서를 등록합니다" },
                    WorkflowMeta { category_key: "cert", label: "의무기록 대리 발급", blurb: "가족 위임장으로 진단서·사본을 발급받습니다" },
                    WorkflowMeta { category_key: "grievance", label: "심사 이의 · 재청구", blurb: "부지급·감액 처분에 대한 재심사를 요청합니다" },
                ],
                departments: depts,
            },
            WorkspaceDomain::Enterprise => DomainProfile {
                domain: self,
                key: self.key(),
                label: self.label(),
                icon: self.icon(),
                subtitle: "세금계산서 · 견적서 · 발주 · 계약 및 법인 위임 심사 (담당자 · 거래처)",
                console_title: "zorogravity 기업·세무 심사 콘솔",
                kiosk_title: "스마트 재무 · 계약 접수 창구",
                reviewer_role: "기업 담당자",
                reviewer_id_label: "임직원 사번",
                reviewer_id_placeholder: "예: E-4088",
                submitter_role: "거래처 · 임직원",
                basis_label: "사규 · 회계 처리 기준",
                kiosk_prompt: "세금계산서, 견적·발주서, 계약서 또는 사원증/신분증을 스캐너에 넣어 주세요",
                workflows: [
                    WorkflowMeta { category_key: "welfare", label: "복지 · 임차비 청구", blurb: "사택·주거비 및 임직원 복리후생을 청구합니다" },
                    WorkflowMeta { category_key: "subsidy", label: "세금계산서 · 경비 정산", blurb: "매입 세금계산서·법인카드 전표를 정산합니다" },
                    WorkflowMeta { category_key: "permit", label: "거래처 · 입찰 등록", blurb: "신규 협력사 및 사업장 자격을 등록합니다" },
                    WorkflowMeta { category_key: "cert", label: "법인인감 · 계약 위임", blurb: "위임장으로 계약서·법인 증명 위임을 확인합니다" },
                    WorkflowMeta { category_key: "grievance", label: "거래 · 컴플라이언스 민원", blurb: "대금·검수 이의 또는 윤리 제보를 접수합니다" },
                ],
                departments: depts,
            },
            WorkspaceDomain::Legal => DomainProfile {
                domain: self,
                key: self.key(),
                label: self.label(),
                icon: self.icon(),
                subtitle: "소장 · 계약서 · 합의서 · 소송위임 심사 (변호사·법무담당자 · 의뢰인)",
                console_title: "zorogravity 법무·송무 심사 콘솔",
                kiosk_title: "스마트 법무 · 사건 접수 창구",
                reviewer_role: "법무담당자",
                reviewer_id_label: "법무 등록번호",
                reviewer_id_placeholder: "예: L-5012",
                submitter_role: "의뢰인 · 대리인",
                basis_label: "관련 법령 · 판례",
                kiosk_prompt: "계약서, 소장·준비서면, 합의서, 소송위임장 또는 신분증을 스캐너에 넣어 주세요",
                workflows: [
                    WorkflowMeta { category_key: "welfare", label: "소송구조 · 법률지원", blurb: "법률구조 지원 및 인지·송달료 청구를 신청합니다" },
                    WorkflowMeta { category_key: "subsidy", label: "화해 · 손해배상 정산", blurb: "합의금·계약 이행금액 및 수임료 정산을 심사합니다" },
                    WorkflowMeta { category_key: "permit", label: "계약 검토 · 인허가", blurb: "계약서 효력·영업허가·등기 요건을 등록합니다" },
                    WorkflowMeta { category_key: "cert", label: "소송위임 · 공증 발급", blurb: "소송위임장과 인감증명으로 대리 자격을 확인합니다" },
                    WorkflowMeta { category_key: "grievance", label: "법률 이의 · 분쟁 조정", blurb: "계약 위반·조정 신청 및 이의 제기를 접수합니다" },
                ],
                departments: depts,
            },
            WorkspaceDomain::Logistics => DomainProfile {
                domain: self,
                key: self.key(),
                label: self.label(),
                icon: self.icon(),
                subtitle: "B/L · 수입신고서 · 송장 · 통관 심사 (관세사·물류담당자 · 화주)",
                console_title: "zorogravity 물류·통관 심사 콘솔",
                kiosk_title: "스마트 통관 · 화물 접수 창구",
                reviewer_role: "관세 · 물류담당자",
                reviewer_id_label: "관세사 · 사번",
                reviewer_id_placeholder: "예: W-6031",
                submitter_role: "화주 · 운송사",
                basis_label: "관세법 · 보세 규정",
                kiosk_prompt: "선하증권(B/L), 상업송장, 수입신고서, 운송장 또는 위임장을 스캐너에 넣어 주세요",
                workflows: [
                    WorkflowMeta { category_key: "welfare", label: "운임 · 보관료 지원", blurb: "물류 바우처·운송보관료 지원금을 신청합니다" },
                    WorkflowMeta { category_key: "subsidy", label: "관세 · 운송비 정산", blurb: "수입관세·부가세·운송장 합계 금액을 정산합니다" },
                    WorkflowMeta { category_key: "permit", label: "보세창고 · 통관 신고", blurb: "보세창고 면적·품목 및 수출입 통관을 신고합니다" },
                    WorkflowMeta { category_key: "cert", label: "통관위임 · 원산지 발급", blurb: "통관위임장과 원산지증명 대리 발급을 확인합니다" },
                    WorkflowMeta { category_key: "grievance", label: "화물사고 · 통관 이의", blurb: "화물 파손·오배송 또는 관세 경정 이의를 접수합니다" },
                ],
                departments: depts,
            },
            WorkspaceDomain::Finance => DomainProfile {
                domain: self,
                key: self.key(),
                label: self.label(),
                icon: self.icon(),
                subtitle: "여신 · 송금 · 재무제표 · 준법 심사 (심사역·회계담당자 · 고객)",
                console_title: "zorogravity 금융·여신 심사 콘솔",
                kiosk_title: "스마트 금융 · 여신 접수 창구",
                reviewer_role: "금융심사역",
                reviewer_id_label: "심사역 행번",
                reviewer_id_placeholder: "예: F-7094",
                submitter_role: "차주 · 고객",
                basis_label: "여신규정 · 금융실명법",
                kiosk_prompt: "대출신청서, 재무제표, 송금확인증, 소득증빙 또는 신분증을 스캐너에 넣어 주세요",
                workflows: [
                    WorkflowMeta { category_key: "welfare", label: "정책자금 · 여신 신청", blurb: "서민금융·주택임차자금·신규 여신을 신청합니다" },
                    WorkflowMeta { category_key: "subsidy", label: "원리금 · 외환 정산", blurb: "송금·결제 전표 및 재무제표 정산 합계를 대조합니다" },
                    WorkflowMeta { category_key: "permit", label: "가맹점 · 담보물 등록", blurb: "신규 여신 사업장·담보물건 및 업태를 심사합니다" },
                    WorkflowMeta { category_key: "cert", label: "잔액 · 금융거래 위임", blurb: "예금잔액·부채증명 대리 발급 위임을 확인합니다" },
                    WorkflowMeta { category_key: "grievance", label: "금융분쟁 · 이의 민원", blurb: "금리인하요구·착오송금·금융 민원을 접수합니다" },
                ],
                departments: depts,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domains_round_trip_and_cover_five_workflows() {
        assert_eq!(WorkspaceDomain::ALL.len(), 7);
        assert_eq!(WorkspaceDomain::from_key("finance"), Some(WorkspaceDomain::Finance));
        for d in WorkspaceDomain::ALL {
            assert_eq!(WorkspaceDomain::from_key(d.key()), Some(d));
            let p = d.profile();
            assert_eq!(p.workflows.len(), 5);
            assert!(!p.departments.is_empty());
            let keys: Vec<&str> = p.workflows.iter().map(|w| w.category_key).collect();
            assert_eq!(keys, vec!["welfare", "subsidy", "permit", "cert", "grievance"]);
        }
        assert_eq!(WorkspaceDomain::Civil.profile().reviewer_role, "공무원");
        assert_eq!(WorkspaceDomain::Education.profile().reviewer_role, "교사");
        assert_eq!(WorkspaceDomain::Education.profile().submitter_role, "학생 · 학부모");
        assert_eq!(WorkspaceDomain::Legal.profile().reviewer_role, "법무담당자");
        assert_eq!(WorkspaceDomain::Logistics.profile().reviewer_role, "관세 · 물류담당자");
        assert_eq!(WorkspaceDomain::Finance.profile().reviewer_role, "금융심사역");
    }
}
