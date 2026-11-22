const USER_ID_KEY = "shenzhi_user_id";

function generateUserId(): string {
  if (typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function getUserId(): string {
  const existing = localStorage.getItem(USER_ID_KEY);
  if (existing) {
    return existing;
  }
  const created = generateUserId();
  localStorage.setItem(USER_ID_KEY, created);
  return created;
}
