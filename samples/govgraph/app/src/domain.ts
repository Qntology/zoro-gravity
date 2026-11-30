export type WorkspaceDomain =
  | "civil"
  | "education"
  | "healthcare"
  | "enterprise"
  | "legal"
  | "logistics"
  | "finance";

export interface WorkflowMeta {
  category_key: "welfare" | "subsidy" | "permit" | "cert" | "grievance";
  label: string;
  blurb: string;
}

export interface DomainChoice {
  domain: WorkspaceDomain;
  key: WorkspaceDomain;
  label: string;
  icon: string;
}

export interface DomainProfile {
  domain: WorkspaceDomain;
  key: WorkspaceDomain;
  label: string;
  icon: string;
  subtitle: string;
  console_title: string;
  kiosk_title: string;
  reviewer_role: string;
  reviewer_id_label: string;
  reviewer_id_placeholder: string;
  submitter_role: string;
  basis_label: string;
  kiosk_prompt: string;
  workflows: WorkflowMeta[];
  domains: DomainChoice[];
}

export const DEFAULT_DOMAIN_CHOICES: DomainChoice[] = [
  { domain: "civil", key: "civil", label: "민원 · 행정", icon: "🏛️" },
  { domain: "education", key: "education", label: "교육 · 시험", icon: "🎓" },
  { domain: "healthcare", key: "healthcare", label: "의료 · 보험", icon: "🏥" },
  { domain: "enterprise", key: "enterprise", label: "기업 · 세무", icon: "🏢" },
  { domain: "legal", key: "legal", label: "법무 · 계약", icon: "⚖️" },
  { domain: "logistics", key: "logistics", label: "물류 · 통관", icon: "🚢" },
  { domain: "finance", key: "finance", label: "금융 · 회계", icon: "🏦" },
];
