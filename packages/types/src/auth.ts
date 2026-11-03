/**
 * LUMO Platform — Shared Authentication & User TypeScript Contracts
 * Parent Organization: ProjectX Hub (https://projectxhub.in)
 * Founder & Owner: Prince Verma
 */

import type { ThemeMode } from "./index";

export type UserRole = "USER" | "DEVELOPER" | "ADMIN" | "OWNER";
export type AccountStatus =
  | "ACTIVE"
  | "PENDING_VERIFICATION"
  | "SUSPENDED"
  | "DELETED";

export interface UserProfile {
  display_name: string;
  bio: string | null;
  organization: string | null;
  timezone: string;
  avatar_url: string | null;
}

export interface UserPreference {
  theme: ThemeMode;
  preferred_language: string;
  default_model_id: string | null;
  memory_enabled: boolean;
  search_citations_enabled: boolean;
  reduced_motion: boolean;
}

export interface LumoUser {
  id: string;
  email: string;
  role: UserRole;
  status: AccountStatus;
  email_verified: boolean;
  email_verified_at: string | null;
  last_login_at: string | null;
  created_at: string;
  profile: UserProfile;
  preferences: UserPreference;
}

export interface AuthSessionResult {
  user: LumoUser;
  csrf_token: string;
  email_delivery_status: string;
  verification_token_dev_only?: string | null;
}

export interface RegisterPayload {
  email: string;
  password: string;
  display_name: string;
  organization?: string;
}

export interface LoginPayload {
  email: string;
  password: string;
  device_label?: string;
}

export interface UpdateProfilePayload {
  display_name?: string;
  bio?: string;
  organization?: string;
  timezone?: string;
}

export interface UpdatePreferencesPayload {
  theme?: ThemeMode;
  preferred_language?: string;
  default_model_id?: string | null;
  memory_enabled?: boolean;
  search_citations_enabled?: boolean;
  reduced_motion?: boolean;
}

export interface SessionRecord {
  id: string;
  device_label: string;
  ip_address: string | null;
  user_agent: string | null;
  created_at: string;
  last_active_at: string;
  expires_at: string;
  is_current: boolean;
}

export interface UserDataExport {
  exported_at: string;
  platform: string;
  parent_organization: string;
  user: LumoUser;
  active_sessions: SessionRecord[];
  audit_events: Array<{
    id: string;
    action: string;
    resource_type: string;
    created_at: string;
    ip_address: string | null;
  }>;
}
