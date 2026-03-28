<template>
  <div class="knowledge-graph">
    <div v-if="loading" class="loading-overlay">
      <el-loading :fullscreen="false" text="图谱加载中..."></el-loading>
    </div>
    <div ref="graphContainer" class="graph-container"></div>
  </div>
</template>

<script setup>
import { ref, onMounted, watch, nextTick } from 'vue'
import * as echarts from 'echarts'

const props = defineProps({
  data: {
    type: Object,
    default: () => ({
      nodes: [],
      links: []
    })
  },
  loading: {
    type: Boolean,
    default: false
  }
})

const graphContainer = ref(null)
let chart = null

const initChart = () => {
  if (graphContainer.value) {
    chart = echarts.init(graphContainer.value)
    updateChart(props.data)
  }
}

const updateChart = (data) => {
  if (!chart) return

  const nodes = data.nodes.map(node => ({
    name: node.name,
    category: node.category,
    symbolSize: 30
  }))

  const links = data.links.map(link => ({
    source: link.source,
    target: link.target,
    value: link.relationship
  }))

  const categories = [...new Set(data.nodes.map(node => node.category))].map(category => ({
    name: category
  }))

  const option = {
    title: {
      text: '知识图谱',
      left: 'center'
    },
    tooltip: {
      formatter: function(params) {
        if (params.dataType === 'edge') {
          return `${params.data.source} → ${params.data.target}: ${params.data.value}`
        } else {
          return `${params.name}<br/>类别: ${params.data.category}`
        }
      }
    },
    legend: {
      data: categories.map(cat => cat.name),
      orient: 'vertical',
      left: 10
    },
    series: [
      {
        type: 'graph',
        layout: 'force',
        data: nodes,
        links: links,
        categories: categories,
        roam: true,
        label: {
          show: true,
          position: 'right',
          formatter: '{b}'
        },
        edgeLabel: {
          show: true,
          formatter: '{c}'
        },
        force: {
          repulsion: 1000,
          edgeLength: [80, 150]
        }
      }
    ]
  }

  chart.setOption(option)
}

const handleResize = () => {
  chart && chart.resize()
}

watch(() => props.data, (newData) => {
  updateChart(newData)
}, { deep: true })

onMounted(() => {
  nextTick(() => {
    initChart()
    window.addEventListener('resize', handleResize)
  })
})

const beforeUnmount = () => {
  chart && chart.dispose()
  window.removeEventListener('resize', handleResize)
}
</script>

<style scoped>
.knowledge-graph {
  width: 100%;
  height: 100%;
}

.graph-container {
  width: 100%;
  height: 100%;
  border: 1px solid #e0e0e0;
  border-radius: 4px;
  background-color: white;
}
</style>
