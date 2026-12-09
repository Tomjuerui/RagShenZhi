<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from "vue";

import { getUserId } from "../utils/user";

const props = defineProps<{ src: string; alt?: string }>();

const objectUrl = ref("");
const failed = ref(false);
let current: string | null = null;

function reset(): void {
  if (current) {
    URL.revokeObjectURL(current);
    current = null;
  }
  objectUrl.value = "";
  failed.value = false;
}

async function load(): Promise<void> {
  reset();
  try {
    const response = await fetch(props.src, {
      headers: { "X-User-Id": getUserId() },
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    current = URL.createObjectURL(await response.blob());
    objectUrl.value = current;
  } catch {
    failed.value = true;
  }
}

watch(() => props.src, load, { immediate: true });
onBeforeUnmount(reset);
</script>

<template>
  <img v-if="objectUrl" :src="objectUrl" :alt="alt ?? ''" />
  <span v-else-if="failed" class="asset-error">图片加载失败</span>
</template>
