<template>
  <div class="history-list">
    <div class="list-header">
      <h3>历史任务列表</h3>
      <el-button type="primary" @click="fetchTasks" :loading="isLoading">
        <el-icon><Refresh /></el-icon>
        刷新
      </el-button>
    </div>
    <el-table :data="tasks" style="width: 100%" @row-click="handleRowClick" :loading="isLoading">
      <el-table-column prop="id" label="任务ID" width="100"></el-table-column>
      <el-table-column prop="type" label="任务类型" width="120"></el-table-column>
      <el-table-column prop="input" label="输入内容"></el-table-column>
      <el-table-column prop="status" label="状态" width="100">
        <template #default="scope">
          <el-tag :type="scope.row.status === '已完成' ? 'success' : scope.row.status === '运行中' ? 'info' : 'warning'">
            {{ scope.row.status }}
          </el-tag>
        </template>
      </el-table-column>
      <el-table-column prop="created_at" label="执行时间" width="180"></el-table-column>
      <el-table-column label="操作" width="220">
        <template #default="scope">
          <el-button size="small" type="primary" @click="handleViewDetails(scope.row)">
            查看详情
          </el-button>
          <el-button size="small" @click="handleDownload(scope.row)">
            下载
          </el-button>
          <el-button size="small" type="danger" @click="handleDelete(scope.row)">
            删除
          </el-button>
        </template>
      </el-table-column>
    </el-table>

    <!-- 任务详情对话框 -->
    <el-dialog
      v-model="dialogVisible"
      title="任务详情"
      width="80%"
      destroy-on-close
    >
      <div class="dialog-content">
        <div class="dialog-header-actions" style="display: flex; justify-content: flex-end; margin-bottom: 15px;">
          <el-button type="primary" size="small" @click="refreshTaskDetail" :loading="isRefreshing">
            <el-icon><Refresh /></el-icon>
            刷新
          </el-button>
        </div>

        <div class="task-info">
          <h3>任务信息</h3>
          <el-descriptions :column="2" border>
            <el-descriptions-item label="任务ID">{{ selectedTask?.id }}</el-descriptions-item>
            <el-descriptions-item label="任务类型">{{ selectedTask?.type }}</el-descriptions-item>
            <el-descriptions-item label="输入内容">{{ selectedTask?.input }}</el-descriptions-item>
            <el-descriptions-item label="执行时间">{{ selectedTask?.createdAt }}</el-descriptions-item>
            <el-descriptions-item label="状态" :span="2">
              <el-tag :type="selectedTask?.status === '已完成' ? 'success' : selectedTask?.status === '运行中' ? 'info' : 'warning'">
                {{ selectedTask?.status }}
              </el-tag>
            </el-descriptions-item>
          </el-descriptions>
        </div>

        <!-- 进度详情展示 -->
        <div class="progress-info" v-if="selectedTask?.status === '运行中' || (selectedTask?.crawl_stage && selectedTask?.crawl_stage !== null)">
          <h3>进度详情</h3>
          <el-descriptions :column="2" border>
            <el-descriptions-item label="当前阶段">{{ selectedTask?.crawl_stage || '未知' }}</el-descriptions-item>
            <el-descriptions-item label="当前轮次">{{ selectedTask?.current_round || 0 }}</el-descriptions-item>
            <el-descriptions-item label="URL处理情况">{{ selectedTask?.urls_processed || 0 }} / {{ (selectedTask?.urls_processed || 0) + (selectedTask?.urls_pending || 0) }}</el-descriptions-item>
            <el-descriptions-item label="文章处理情况">{{ selectedTask?.articles_processed || 0 }} / {{ (selectedTask?.articles_processed || 0) + (selectedTask?.articles_pending || 0) }}</el-descriptions-item>
            <el-descriptions-item label="预计剩余时间" :span="2">
              {{ formatTime(selectedTask?.estimated_time_remaining || 0) }}
            </el-descriptions-item>
          </el-descriptions>
        </div>

        <div class="graph-container" v-if="selectedTask?.result">
          <h3>知识图谱</h3>
          <KnowledgeGraph :data="selectedTask.result"></KnowledgeGraph>
        </div>
      </div>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { useTaskStore } from '../store'
import KnowledgeGraph from './KnowledgeGraph.vue'
import api from '../utils/api'
import { Refresh } from '@element-plus/icons-vue'

const taskStore = useTaskStore()

const dialogVisible = ref(false)
const selectedTask = ref(null)
const tasks = ref([])
const isLoading = ref(false)
const isRefreshing = ref(false)

// 获取任务列表
const fetchTasks = async () => {
  try {
    isLoading.value = true
    const response = await api.get('/api/tasks/')
    tasks.value = response
  } catch (error) {
    console.error('获取任务列表失败:', error)
  } finally {
    isLoading.value = false
  }
}

// 刷新任务详情
const refreshTaskDetail = async () => {
  if (!selectedTask.value) return
  
  try {
    isRefreshing.value = true
    const response = await api.get(`/api/tasks/${selectedTask.value.id}`)
    // 更新选中的任务详情
    selectedTask.value = { ...selectedTask.value, ...response }
  } catch (error) {
    console.error('刷新任务详情失败:', error)
    alert('刷新任务详情失败，请重试')
  } finally {
    isRefreshing.value = false
  }
}

// 格式化时间（秒）为可读格式
const formatTime = (seconds) => {
  if (seconds < 60) {
    return `${seconds.toFixed(1)}秒`
  } else if (seconds < 3600) {
    return `${(seconds / 60).toFixed(1)}分钟`
  } else {
    return `${(seconds / 3600).toFixed(1)}小时`
  }
}

// 组件挂载时获取任务列表
onMounted(() => {
  fetchTasks()
})

// 行点击事件
const handleRowClick = (row) => {
  selectedTask.value = row
  taskStore.setCurrentTask(row)
}

// 查看详情
const handleViewDetails = async (row) => {
  try {
    isLoading.value = true
    // 如果有graph_id，获取知识图谱数据
    if (row.graph_id) {
      const graphData = await api.get(`/api/graphs/${row.graph_id}`)
      
      // 创建节点ID到节点名称的映射
      const nodeIdToName = {}
      graphData.nodes.forEach(node => {
        nodeIdToName[node.id] = node.name
      })
      
      // 转换图谱数据格式以适应KnowledgeGraph组件
      row.result = {
        nodes: graphData.nodes.map(node => ({
          name: node.name,
          category: node.category
        })),
        links: graphData.edges.map(edge => ({
          source: nodeIdToName[edge.source] || edge.source,
          target: nodeIdToName[edge.target] || edge.target,
          relationship: edge.relationship
        }))
      }
    }
    selectedTask.value = row
    dialogVisible.value = true
  } catch (error) {
    console.error('获取图谱数据失败:', error)
    alert('获取图谱数据失败，请重试')
  } finally {
    isLoading.value = false
  }
}

// 下载结果
const handleDownload = async (row) => {
  try {
    if (!row.graph_id) {
      alert('该任务没有关联的知识图谱')
      return
    }
    
    isLoading.value = true
    const graphData = await api.get(`/api/graphs/${row.graph_id}`)
    const dataStr = JSON.stringify(graphData, null, 2)
    const dataBlob = new Blob([dataStr], { type: 'application/json' })
    const url = URL.createObjectURL(dataBlob)
    const link = document.createElement('a')
    link.href = url
    link.download = `knowledge-graph-${row.id}.json`
    link.click()
    URL.revokeObjectURL(url)
  } catch (error) {
    console.error('下载图谱失败:', error)
    alert('下载图谱失败，请重试')
  } finally {
    isLoading.value = false
  }
}

// 删除任务
const handleDelete = async (row) => {
  try {
    // 显示确认对话框
    const confirmDelete = window.confirm('确定要删除该任务吗？此操作不可恢复。')
    if (!confirmDelete) {
      return
    }
    
    isLoading.value = true
    await api.delete(`/api/tasks/${row.id}`)
    // 重新获取任务列表
    await fetchTasks()
  } catch (error) {
    console.error('删除任务失败:', error)
    alert('删除任务失败，请重试')
  } finally {
    isLoading.value = false
  }
}
</script>

<style scoped>
.history-list {
  margin-top: 20px;
}

.list-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 20px;
}

.list-header h3 {
  margin: 0;
  color: #333;
  font-size: 18px;
  font-weight: bold;
}

.dialog-content {
  padding: 20px;
}

.task-info {
  margin-bottom: 30px;
}

.graph-container {
  margin-top: 20px;
  height: 500px;
}

h3 {
  margin-bottom: 15px;
  color: #333;
  font-size: 16px;
  font-weight: bold;
}
</style>
