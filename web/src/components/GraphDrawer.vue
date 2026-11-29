<script setup lang="ts">
import cytoscape from "cytoscape";
import {
  NAlert,
  NButton,
  NDrawer,
  NDrawerContent,
  NEmpty,
  NSpace,
  NSpin,
  NText,
} from "naive-ui";
import { computed, nextTick, onBeforeUnmount, ref, watch } from "vue";

import { getDocumentGraph } from "../api/knowledge";
import type { DocumentItem, GraphView } from "../types";

type Core = cytoscape.Core;

const TYPE_COLORS: Record<string, string> = {
  PERSON: "#5470c6",
  ORGANIZATION: "#91cc75",
  LOCATION: "#fac858",
  EVENT: "#ee6666",
  PRODUCT: "#73c0de",
  OTHER: "#9a60b4",
};

const props = defineProps<{ show: boolean; doc: DocumentItem | null }>();
const emit = defineEmits<{ "update:show": [value: boolean] }>();

const container = ref<HTMLDivElement | null>(null);
const graph = ref<GraphView | null>(null);
const loading = ref(false);
const errorText = ref("");
const graphReady = ref(false);
let cy: Core | null = null;

const hasVertices = computed(
  () => (graph.value?.vertices.length ?? 0) > 0,
);

function destroyGraph(): void {
  cy?.destroy();
  cy = null;
  graphReady.value = false;
}

function renderGraph(): void {
  destroyGraph();
  if (!container.value || !graph.value || graph.value.vertices.length === 0) {
    return;
  }

  const elements: cytoscape.ElementDefinition[] = [
    ...graph.value.vertices.map((vertex) => ({
      data: {
        id: vertex.id,
        label: vertex.name,
        type: vertex.type,
        color: TYPE_COLORS[vertex.type] ?? TYPE_COLORS.OTHER,
      },
    })),
    ...graph.value.edges.map((edge) => ({
      data: {
        id: edge.id,
        source: edge.source,
        target: edge.target,
        label: edge.description,
        weight: edge.weight,
      },
    })),
  ];

  const style: cytoscape.StylesheetStyle[] = [
    {
      selector: "node",
      style: {
        label: "data(label)",
        "background-color": "data(color)",
        "text-valign": "center",
        "text-halign": "center",
        "font-size": 11,
        color: "#1f2329",
        "text-outline-color": "#ffffff",
        "text-outline-width": 2,
        width: 30,
        height: 30,
      },
    },
    {
      selector: "edge",
      style: {
        width: 1.5,
        "line-color": "#b0b7c3",
        "target-arrow-color": "#b0b7c3",
        "target-arrow-shape": "triangle",
        "curve-style": "bezier",
        label: "data(label)",
        "font-size": 9,
        color: "#6b7280",
      },
    },
  ];

  cy = cytoscape({
    container: container.value,
    elements,
    style,
    layout: { name: "cose", animate: false, padding: 30, randomize: true },
    wheelSensitivity: 0.2,
  });
  graphReady.value = true;
  requestAnimationFrame(() => {
    cy?.resize();
    cy?.fit();
  });
}

async function loadGraph(): Promise<void> {
  if (!props.doc) {
    return;
  }
  loading.value = true;
  try {
    graph.value = await getDocumentGraph(props.doc.id);
    errorText.value = "";
    await nextTick();
    renderGraph();
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : String(error);
  } finally {
    loading.value = false;
  }
}

function relayout(): void {
  cy?.layout({ name: "cose", animate: false, padding: 30, randomize: true }).run();
  cy?.fit();
}

watch(
  () => [props.show, props.doc?.id] as const,
  ([show]) => {
    if (show && props.doc) {
      void loadGraph();
    } else {
      destroyGraph();
      graph.value = null;
      errorText.value = "";
    }
  },
  { immediate: true },
);

onBeforeUnmount(destroyGraph);
</script>

<template>
  <n-drawer
    :show="show"
    :width="880"
    placement="right"
    @update:show="emit('update:show', $event)"
  >
    <n-drawer-content :title="doc ? `图谱 · ${doc.title}` : '图谱'" closable>
      <n-space align="center" justify="space-between" class="graph-toolbar">
        <n-text v-if="graph" depth="3">
          {{ graph.vertices.length }} 个实体 · {{ graph.edges.length }} 条关系
        </n-text>
        <n-text v-else depth="3">加载中…</n-text>
        <n-button size="small" :disabled="!graphReady" @click="relayout">
          重新布局
        </n-button>
      </n-space>

      <n-alert v-if="errorText" type="error">{{ errorText }}</n-alert>
      <n-alert v-else-if="graph?.truncated" type="warning">
        图较大，已截断：显示 {{ graph.vertices.length }}/{{
          graph.vertex_total
        }}
        个实体，{{ graph.edges.length }}/{{ graph.edge_total }} 条关系
      </n-alert>

      <n-spin :show="loading">
        <n-empty
          v-if="!loading && graph && !hasVertices"
          description="该文档尚未抽取到实体"
        />
        <div v-show="hasVertices" ref="container" class="graph-canvas" />
      </n-spin>
    </n-drawer-content>
  </n-drawer>
</template>
