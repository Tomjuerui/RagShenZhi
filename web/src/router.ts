import { createRouter, createWebHistory } from "vue-router";

import ChatView from "./views/ChatView.vue";
import KnowledgeView from "./views/KnowledgeView.vue";

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: "/", redirect: "/knowledge" },
    { path: "/knowledge", component: KnowledgeView },
    { path: "/chat", component: ChatView },
  ],
});

export default router;
