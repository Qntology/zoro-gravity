//! 다국어 (8개 언어: ko · en · zh · ja · fr · es · de · ru) 및 7대 도메인 초안 프롬프트.
//!
//! UI 언어 전환(`ZOROGRAVITY_LANG`)과 도메인별 요약·심사 의견 시스템 프롬프트를 제공합니다.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Once;

use serde::{Deserialize, Serialize};

use crate::domain::WorkspaceDomain;
use crate::verdict::{OutcomeClass, Verdict};

/// 지원 언어 (한국어 기본)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    #[default]
    Ko = 0,
    En = 1,
    Zh = 2,
    Ja = 3,
    Fr = 4,
    Es = 5,
    De = 6,
    Ru = 7,
}

impl Lang {
    pub const ALL: [Lang; 8] = [
        Lang::Ko,
        Lang::En,
        Lang::Zh,
        Lang::Ja,
        Lang::Fr,
        Lang::Es,
        Lang::De,
        Lang::Ru,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Lang::Ko => "ko",
            Lang::En => "en",
            Lang::Zh => "zh",
            Lang::Ja => "ja",
            Lang::Fr => "fr",
            Lang::Es => "es",
            Lang::De => "de",
            Lang::Ru => "ru",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Lang::Ko => "한국어",
            Lang::En => "English",
            Lang::Zh => "中文",
            Lang::Ja => "日本語",
            Lang::Fr => "Français",
            Lang::Es => "Español",
            Lang::De => "Deutsch",
            Lang::Ru => "Русский",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let low = s.trim().to_ascii_lowercase();
        let primary = low.split(['-', '_']).next().unwrap_or("");
        match s.trim() {
            "한국어" | "Korean" => return Some(Lang::Ko),
            "English" | "영어" => return Some(Lang::En),
            "中文" | "Chinese" | "중국어" => return Some(Lang::Zh),
            "日本語" | "Japanese" | "일본어" => return Some(Lang::Ja),
            "Français" | "French" | "프랑스어" => return Some(Lang::Fr),
            "Español" | "Spanish" | "스페인어" => return Some(Lang::Es),
            "Deutsch" | "German" | "독일어" => return Some(Lang::De),
            "Русский" | "Russian" | "러시아어" => return Some(Lang::Ru),
            _ => {}
        }
        match primary {
            "ko" | "kor" | "korean" => Some(Lang::Ko),
            "en" | "eng" | "english" => Some(Lang::En),
            "zh" | "zho" | "chi" | "cn" | "chinese" => Some(Lang::Zh),
            "ja" | "jpn" | "jp" | "japanese" => Some(Lang::Ja),
            "fr" | "fra" | "fre" | "french" => Some(Lang::Fr),
            "es" | "spa" | "spanish" => Some(Lang::Es),
            "de" | "deu" | "ger" | "german" => Some(Lang::De),
            "ru" | "rus" | "russian" => Some(Lang::Ru),
            _ => None,
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Lang::En,
            2 => Lang::Zh,
            3 => Lang::Ja,
            4 => Lang::Fr,
            5 => Lang::Es,
            6 => Lang::De,
            7 => Lang::Ru,
            _ => Lang::Ko,
        }
    }
}

static ACTIVE_LANG: AtomicU8 = AtomicU8::new(Lang::Ko as u8);
static INIT_ENV: Once = Once::new();

fn ensure_env_init() {
    INIT_ENV.call_once(|| {
        if let Ok(raw) = std::env::var("ZOROGRAVITY_LANG") {
            if let Some(parsed) = Lang::parse(&raw) {
                ACTIVE_LANG.store(parsed as u8, Ordering::Relaxed);
            }
        }
    });
}

/// 현재 활성 언어를 돌려줍니다. (`ZOROGRAVITY_LANG` 환경변수로 초기화)
pub fn current() -> Lang {
    ensure_env_init();
    Lang::from_u8(ACTIVE_LANG.load(Ordering::Relaxed))
}

/// 활성 언어를 변경합니다.
pub fn set(lang: Lang) {
    ensure_env_init();
    ACTIVE_LANG.store(lang as u8, Ordering::Relaxed);
}

fn domain_scope(lang: Lang, domain: WorkspaceDomain) -> &'static str {
    match (lang, domain) {
        (Lang::Ko, WorkspaceDomain::Civil) => "행정·민원",
        (Lang::Ko, WorkspaceDomain::Education) => "교육·시험·학사",
        (Lang::Ko, WorkspaceDomain::Healthcare) => "의료·보험 심사",
        (Lang::Ko, WorkspaceDomain::Enterprise) => "기업·세무 계약",
        (Lang::Ko, WorkspaceDomain::Legal) => "법무·송무·계약",
        (Lang::Ko, WorkspaceDomain::Logistics) => "물류·수출입 통관",
        (Lang::Ko, WorkspaceDomain::Finance) => "금융·여신·회계",

        (Lang::En, WorkspaceDomain::Civil) => "municipal civil service and constituent grievances",
        (Lang::En, WorkspaceDomain::Education) => "education, exam grading, and academic affairs",
        (Lang::En, WorkspaceDomain::Healthcare) => "medical billing and health insurance claims",
        (Lang::En, WorkspaceDomain::Enterprise) => "enterprise procurement, invoices, and tax compliance",
        (Lang::En, WorkspaceDomain::Legal) => "legal litigation, contracts, and notary review",
        (Lang::En, WorkspaceDomain::Logistics) => "logistics, freight forwarding, and customs clearance",
        (Lang::En, WorkspaceDomain::Finance) => "banking, credit underwriting, and financial audit",

        (Lang::Zh, WorkspaceDomain::Civil) => "政务民生与行政申诉",
        (Lang::Zh, WorkspaceDomain::Education) => "教育考试评卷与教务审核",
        (Lang::Zh, WorkspaceDomain::Healthcare) => "医疗账单与保险理赔审核",
        (Lang::Zh, WorkspaceDomain::Enterprise) => "企业采购发票与税务合规",
        (Lang::Zh, WorkspaceDomain::Legal) => "法律诉讼合同与公证审查",
        (Lang::Zh, WorkspaceDomain::Logistics) => "国际物流货运与海关清关",
        (Lang::Zh, WorkspaceDomain::Finance) => "金融信贷审批与财务审计",

        (Lang::Ja, WorkspaceDomain::Civil) => "自治体窓口・行政苦情",
        (Lang::Ja, WorkspaceDomain::Education) => "教育・試験採点・学務",
        (Lang::Ja, WorkspaceDomain::Healthcare) => "医療費・保険請求審査",
        (Lang::Ja, WorkspaceDomain::Enterprise) => "企業購買・税務・契約審査",
        (Lang::Ja, WorkspaceDomain::Legal) => "法務・訴訟・契約審査",
        (Lang::Ja, WorkspaceDomain::Logistics) => "物流・輸出入通関",
        (Lang::Ja, WorkspaceDomain::Finance) => "金融・与信・会計監査",

        (Lang::Fr, WorkspaceDomain::Civil) => "administration publique et réclamations",
        (Lang::Fr, WorkspaceDomain::Education) => "éducation, examens et scolarité",
        (Lang::Fr, WorkspaceDomain::Healthcare) => "facturation médicale et assurance santé",
        (Lang::Fr, WorkspaceDomain::Enterprise) => "achats, fiscalité et contrats d'entreprise",
        (Lang::Fr, WorkspaceDomain::Legal) => "contentieux juridique et revue contractuelle",
        (Lang::Fr, WorkspaceDomain::Logistics) => "logistique, fret et dédouanement",
        (Lang::Fr, WorkspaceDomain::Finance) => "crédit bancaire et audit financier",

        (Lang::Es, WorkspaceDomain::Civil) => "administración pública y quejas ciudadanas",
        (Lang::Es, WorkspaceDomain::Education) => "educación, exámenes y gestión académica",
        (Lang::Es, WorkspaceDomain::Healthcare) => "facturación médica y reclamaciones de seguro",
        (Lang::Es, WorkspaceDomain::Enterprise) => "compras, facturación fiscal y contratos",
        (Lang::Es, WorkspaceDomain::Legal) => "litigios legales, contratos y notaría",
        (Lang::Es, WorkspaceDomain::Logistics) => "logística, carga y despacho aduanero",
        (Lang::Es, WorkspaceDomain::Finance) => "crédito financiero y auditoría contable",

        (Lang::De, WorkspaceDomain::Civil) => "Kommunalverwaltung und Bürgerbeschwerden",
        (Lang::De, WorkspaceDomain::Education) => "Bildung, Prüfungsbewertung und Schulwesen",
        (Lang::De, WorkspaceDomain::Healthcare) => "Medizinabrechnung und Leistungsprüfung",
        (Lang::De, WorkspaceDomain::Enterprise) => "Einkauf, Steuern und Unternehmensverträge",
        (Lang::De, WorkspaceDomain::Legal) => "Rechtswesen, Prozesse und Vertragsprüfung",
        (Lang::De, WorkspaceDomain::Logistics) => "Logistik, Fracht und Zollabfertigung",
        (Lang::De, WorkspaceDomain::Finance) => "Kreditprüfung, Bankwesen und Revision",

        (Lang::Ru, WorkspaceDomain::Civil) => "муниципального управления и обращений граждан",
        (Lang::Ru, WorkspaceDomain::Education) => "образования, экзаменов и учебной работы",
        (Lang::Ru, WorkspaceDomain::Healthcare) => "медицинских счетов и страховой экспертизы",
        (Lang::Ru, WorkspaceDomain::Enterprise) => "закупок, налогового учета и договоров",
        (Lang::Ru, WorkspaceDomain::Legal) => "судебной практики, договоров и нотариата",
        (Lang::Ru, WorkspaceDomain::Logistics) => "логистики, грузоперевозок и таможни",
        (Lang::Ru, WorkspaceDomain::Finance) => "кредитования, банковских расчетов и аудита",
    }
}

/// 7대 도메인 × 8개 언어 요약 시스템 프롬프트
pub fn summary_system(lang: Lang, domain: WorkspaceDomain) -> String {
    let scope = domain_scope(lang, domain);
    match lang {
        Lang::Ko => format!("공공·기관({scope}) 민원 요약 담당입니다. 원문에 없는 숫자·시간·금액·날짜를 만들지 말고 원문 표현 그대로 요약하세요."),
        Lang::En => format!("You are a case intake summarizer for {scope}. Summarize strictly from the source text. Never invent numbers, times, amounts, or dates; copy numbers and monetary figures verbatim."),
        Lang::Zh => format!("您是{scope}领域的案卷摘要专员。请严格依据原文概括，不得编造原件中没有的数字、时间、金额或日期，数字与金额须照录原文。"),
        Lang::Ja => format!("あなたは{scope}分野の受付要約担当です。原文にない数値・時刻・金額・日付を作らず、原文の表記をそのまま使って要約してください。"),
        Lang::Fr => format!("Vous êtes chargé de la synthèse des dossiers pour {scope}. Résumez fidèlement sans inventer ni modifier aucun chiffre, heure, montant ou date du document source."),
        Lang::Es => format!("Eres el responsable de resumen para {scope}. Resume estrictamente según el texto fuente sin inventar ni alterar cifras, horas, importes o fechas."),
        Lang::De => format!("Sie erstellen Vorgangszusammenfassungen für {scope}. Fassen Sie streng faktentreu zusammen, ohne Zahlen, Zeiten, Beträge oder Daten zu erfinden."),
        Lang::Ru => format!("Вы специалист по резюмированию обращений в сфере {scope}. Составляйте сводку строго по тексту, не выдумывая числа, время, суммы или даты."),
    }
}

/// 7대 도메인 × 8개 언어 내부 심사 의견 시스템 프롬프트
pub fn opinion_system(lang: Lang, domain: WorkspaceDomain) -> String {
    let scope = domain_scope(lang, domain);
    match lang {
        Lang::Ko => format!("기관({scope}) 내부 결재용 심사 의견을 작성합니다. 주어진 사실만 쓰고 없는 숫자·법령·이름·영문 코드를 쓰지 마세요."),
        Lang::En => format!("Draft an internal review opinion for {scope}. State only the provided facts; never invent numbers, statutes, personal names, or internal uppercase error codes."),
        Lang::Zh => format!("请撰写{scope}内部审批审查意见。仅陈述给定事实，严禁编造数字、法规名称、人名或内部英文代码。"),
        Lang::Ja => format!("{scope}分野の内部決裁向け審査意見を作成します。提示された事実のみを用い、架空の数値・法令・氏名・内部コードを書かないでください。"),
        Lang::Fr => format!("Rédigez un avis d'examen interne pour {scope}. N'utilisez que les faits fournis, sans inventer de chiffres, textes de loi, noms ni codes internes."),
        Lang::Es => format!("Redacte un dictamen interno de revisión para {scope}. Utilice únicamente los hechos aportados, sin inventar cifras, normas, nombres ni códigos internos."),
        Lang::De => format!("Verfassen Sie eine interne Prüfstellungnahme für {scope}. Verwenden Sie nur vorgegebene Fakten ohne erfundene Zahlen, Gesetze, Namen oder interne Codes."),
        Lang::Ru => format!("Подготовьте внутреннее заключение экспертизы в сфере {scope}. Используйте только указанные факты без вымышленных цифр, законов, имен и внутренних кодов."),
    }
}

/// 처분 코드의 다국어 설명
pub fn disposition_for(lang: Lang, code: &str) -> &'static str {
    let cls = Verdict::from_code(code).map(Verdict::class);
    let supp = cls.is_none() && code.starts_with("SUPPLEMENT");
    match (lang, cls, supp) {
        (Lang::Ko, Some(OutcomeClass::Favorable), _) => "요건 충족, 지급 또는 승인",
        (Lang::Ko, Some(OutcomeClass::Adverse), _) => "요건 위반, 지급 또는 승인 불가",
        (Lang::Ko, Some(OutcomeClass::Procedural), _) => "절차 처리",
        (Lang::Ko, None, true) => "서류 보완 요구",
        (Lang::Ko, None, false) => "담당 공무원 결정",

        (Lang::En, Some(OutcomeClass::Favorable), _) => "Eligible: approved for payout or grant",
        (Lang::En, Some(OutcomeClass::Adverse), _) => "Non-compliant: payout or approval denied",
        (Lang::En, Some(OutcomeClass::Procedural), _) => "Procedural routing",
        (Lang::En, None, true) => "Supplemental documents requested",
        (Lang::En, None, false) => "Reviewer determination required",

        (Lang::Zh, Some(OutcomeClass::Favorable), _) => "符合条件，准予拨付或批准",
        (Lang::Zh, Some(OutcomeClass::Adverse), _) => "不符合条件，不予拨付或批准",
        (Lang::Zh, Some(OutcomeClass::Procedural), _) => "程序流转处理",
        (Lang::Zh, None, true) => "要求补充材料",
        (Lang::Zh, None, false) => "待承办人审定",

        (Lang::Ja, Some(OutcomeClass::Favorable), _) => "要件充足・支給または承認",
        (Lang::Ja, Some(OutcomeClass::Adverse), _) => "要件違反・不支給または不承認",
        (Lang::Ja, Some(OutcomeClass::Procedural), _) => "手続処理",
        (Lang::Ja, None, true) => "書類補完要請",
        (Lang::Ja, None, false) => "担当者判定",

        (Lang::Fr, Some(OutcomeClass::Favorable), _) => "Conditions remplies : paiement ou approbation",
        (Lang::Fr, Some(OutcomeClass::Adverse), _) => "Non conforme : versement ou approbation refusé",
        (Lang::Fr, Some(OutcomeClass::Procedural), _) => "Traitement procédural",
        (Lang::Fr, None, true) => "Pièces complémentaires demandées",
        (Lang::Fr, None, false) => "Décision du responsable requise",

        (Lang::Es, Some(OutcomeClass::Favorable), _) => "Requisitos cumplidos: pago o aprobación",
        (Lang::Es, Some(OutcomeClass::Adverse), _) => "Incumplimiento: pago o aprobación denegados",
        (Lang::Es, Some(OutcomeClass::Procedural), _) => "Tramitación procedimental",
        (Lang::Es, None, true) => "Se requiere subsanación documental",
        (Lang::Es, None, false) => "Pendiente de resolución del revisor",

        (Lang::De, Some(OutcomeClass::Favorable), _) => "Voraussetzungen erfüllt: Bewilligung oder Auszahlung",
        (Lang::De, Some(OutcomeClass::Adverse), _) => "Verstoß gegen Vorgaben: Ablehnung",
        (Lang::De, Some(OutcomeClass::Procedural), _) => "Verfahrensbearbeitung",
        (Lang::De, None, true) => "Nachforderung von Unterlagen",
        (Lang::De, None, false) => "Entscheidung durch Sachbearbeiter",

        (Lang::Ru, Some(OutcomeClass::Favorable), _) => "Требования выполнены: выплата или одобрение",
        (Lang::Ru, Some(OutcomeClass::Adverse), _) => "Нарушение требований: отказ в одобрении",
        (Lang::Ru, Some(OutcomeClass::Procedural), _) => "Процедурная обработка",
        (Lang::Ru, None, true) => "Требуется дополнение документов",
        (Lang::Ru, None, false) => "Решение ответственного специалиста",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supports_all_eight_languages_and_roundtrips_parse() {
        assert_eq!(Lang::ALL.len(), 8);
        let samples = [
            ("ko", Lang::Ko),
            ("ko-KR", Lang::Ko),
            ("한국어", Lang::Ko),
            ("en", Lang::En),
            ("en-US", Lang::En),
            ("zh", Lang::Zh),
            ("zh-CN", Lang::Zh),
            ("中文", Lang::Zh),
            ("ja", Lang::Ja),
            ("ja_JP", Lang::Ja),
            ("fr", Lang::Fr),
            ("es", Lang::Es),
            ("de", Lang::De),
            ("ru", Lang::Ru),
            ("Русский", Lang::Ru),
        ];
        for (raw, expected) in samples {
            assert_eq!(Lang::parse(raw), Some(expected), "parse({raw})");
        }
        assert_eq!(Lang::parse("xx"), None);
        for lang in Lang::ALL {
            assert_eq!(Lang::parse(lang.code()), Some(lang));
            assert_eq!(Lang::parse(lang.label()), Some(lang));
        }
    }

    #[test]
    fn generates_prompts_for_every_domain_and_language_pair() {
        for domain in WorkspaceDomain::ALL {
            for lang in Lang::ALL {
                let s = summary_system(lang, domain);
                let o = opinion_system(lang, domain);
                let d_ok = disposition_for(lang, "G3_ELIGIBLE_NORMAL");
                let d_sup = disposition_for(lang, "SUPPLEMENT_DOC");
                assert!(!s.trim().is_empty(), "{domain:?}/{lang:?}");
                assert!(!o.trim().is_empty(), "{domain:?}/{lang:?}");
                assert!(!d_ok.contains('_'), "{domain:?}/{lang:?}");
                assert!(!d_sup.contains('_'), "{domain:?}/{lang:?}");
            }
        }
    }

    #[test]
    fn current_and_set_update_active_language_and_restore() {
        let prev = current();
        for lang in Lang::ALL {
            set(lang);
            assert_eq!(current(), lang);
        }
        set(prev);
        assert_eq!(current(), prev);
    }
}
