<template>
  <div class="task-form">
    <!-- 一键生成 -->
    <el-card v-if="showTypes.includes('oneClick')" class="task-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <span>一键生成</span>
        </div>
      </template>
      <el-form :model="oneClickForm" label-width="100px">
        <el-form-item label="科研人物">
          <el-input v-model="oneClickForm.personName" placeholder="请输入科研人物姓名"></el-input>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleOneClickGenerate" :loading="isLoading">生成知识图谱</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- 深度搜索 -->
    <el-card v-if="showTypes.includes('deepSearch')" class="task-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <span>深度搜索</span>
        </div>
      </template>
      <el-form :model="deepSearchForm" label-width="100px">
        <el-form-item label="搜索关键词">
          <el-input v-model="deepSearchForm.keyword" placeholder="请输入搜索关键词"></el-input>
        </el-form-item>
        <el-form-item label="搜索深度">
          <el-slider v-model="deepSearchForm.depth" :min="1" :max="5" :marks="{1: '1', 2: '2', 3: '3', 4: '4', 5: '5'}"></el-slider>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleDeepSearch" :loading="isLoading">深度搜索</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- 从文本构建 -->
    <el-card v-if="showTypes.includes('textBuild')" class="task-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <span>从文本构建</span>
        </div>
      </template>
      <el-form :model="textBuildForm" label-width="100px">
        <el-form-item label="文本输入">
          <el-input
            v-model="textBuildForm.text"
            type="textarea"
            :rows="5"
            placeholder="请输入科研文本"
          ></el-input>
        </el-form-item>
        <el-form-item label="文件上传">
          <el-upload
            class="upload-demo"
            action="#"
            :auto-upload="false"
            :on-change="handleFileChange"
            :file-list="fileList"
            accept=".txt,.pdf,.json"
          >
            <el-button type="primary">选择文件</el-button>
            <template #tip>
              <div class="el-upload__tip">
                支持上传 TXT、PDF、JSON 格式文件
              </div>
            </template>
          </el-upload>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleTextBuild" :loading="isLoading">构建知识图谱</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- 从持久化文章抽取 -->
    <el-card v-if="showTypes.includes('persistentArticles')" class="task-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <span>从持久化文章抽取</span>
        </div>
      </template>
      <el-form :model="persistentArticlesForm" label-width="150px">
        <el-form-item label="文章目录路径" required>
          <el-input 
            v-model="persistentArticlesForm.articlesDir" 
            placeholder="请输入持久化文章所在目录的绝对路径"
            style="width: 100%"
          ></el-input>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handlePersistentArticlesExtract" :loading="isLoading">开始抽取</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- 进度条 -->
    <el-progress v-if="progress > 0 && progress < 100" :percentage="progress" :stroke-width="20"></el-progress>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import { useTaskStore } from '../store'
import api from '../utils/api'

const props = defineProps({
  showTypes: {
    type: Array,
    default: () => ['oneClick', 'deepSearch', 'textBuild']
  }
})

const taskStore = useTaskStore()

const isLoading = ref(false)
const progress = ref(0)
const fileList = ref([])

// 一键生成表单
const oneClickForm = ref({
  personName: ''
})

// 深度搜索表单
const deepSearchForm = ref({
  keyword: '',
  depth: 3
})

// 从文本构建表单
const textBuildForm = ref({
  text: ''
})

// 从持久化文章抽取表单
const persistentArticlesForm = ref({
  articlesDir: ''
})



// 一键生成
const handleOneClickGenerate = async () => {
  if (!oneClickForm.value.personName) {
    return
  }
  
  try {
    isLoading.value = true
    
    // 调用真实API创建任务
    const task = await api.post('/api/tasks/', {
      type: '一键生成',
      input: oneClickForm.value.personName,
      params: {}
    })
    
    // 添加到任务列表
    taskStore.addTask({
      id: task.id,
      type: task.type,
      input: task.input,
      status: task.status,
      createdAt: task.created_at,
      graph_id: task.graph_id,
      crawl_stage: task.crawl_stage,
      current_round: task.current_round,
      urls_processed: task.urls_processed,
      urls_pending: task.urls_pending,
      articles_processed: task.articles_processed,
      articles_pending: task.articles_pending,
      average_url_time: task.average_url_time,
      average_article_time: task.average_article_time,
      estimated_time_remaining: task.estimated_time_remaining
    })
    

    
    // 重置表单
    oneClickForm.value.personName = ''
  } catch (error) {
    console.error('创建任务失败:', error)
    alert('创建任务失败，请重试')
  } finally {
    isLoading.value = false
  }
}

// 深度搜索
const handleDeepSearch = async () => {
  if (!deepSearchForm.value.keyword) {
    return
  }
  
  try {
    isLoading.value = true
    
    // 调用真实API创建任务
    const task = await api.post('/api/tasks/', {
      type: '深度搜索',
      input: deepSearchForm.value.keyword,
      params: { depth: deepSearchForm.value.depth }
    })
    
    // 添加到任务列表
    taskStore.addTask({
      id: task.id,
      type: task.type,
      input: `${task.input} (深度: ${deepSearchForm.value.depth})`,
      status: task.status,
      createdAt: task.created_at,
      graph_id: task.graph_id,
      crawl_stage: task.crawl_stage,
      current_round: task.current_round,
      urls_processed: task.urls_processed,
      urls_pending: task.urls_pending,
      articles_processed: task.articles_processed,
      articles_pending: task.articles_pending,
      average_url_time: task.average_url_time,
      average_article_time: task.average_article_time,
      estimated_time_remaining: task.estimated_time_remaining
    })
    

    
    // 重置表单
    deepSearchForm.value.keyword = ''
    deepSearchForm.value.depth = 3
  } catch (error) {
    console.error('创建任务失败:', error)
    alert('创建任务失败，请重试')
  } finally {
    isLoading.value = false
  }
}

// 文件变化处理
const handleFileChange = (file) => {
  fileList.value = [file]
  // 这里可以添加文件读取逻辑
}

// 从文本构建
const handleTextBuild = async () => {
  if (!textBuildForm.value.text && fileList.value.length === 0) {
    return
  }
  
  try {
    isLoading.value = true
    
    // 获取输入内容
    const inputText = textBuildForm.value.text || fileList.value[0].name
    
    // 调用真实API创建任务
    const task = await api.post('/api/tasks/', {
      type: '从文本构建',
      input: inputText,
      params: {}
    })
    
    // 添加到任务列表
    taskStore.addTask({
      id: task.id,
      type: task.type,
      input: inputText.length > 50 ? inputText.substring(0, 50) + '...' : inputText,
      status: task.status,
      createdAt: task.created_at,
      graph_id: task.graph_id,
      crawl_stage: task.crawl_stage,
      current_round: task.current_round,
      urls_processed: task.urls_processed,
      urls_pending: task.urls_pending,
      articles_processed: task.articles_processed,
      articles_pending: task.articles_pending,
      average_url_time: task.average_url_time,
      average_article_time: task.average_article_time,
      estimated_time_remaining: task.estimated_time_remaining
    })
    

    
    // 重置表单
    textBuildForm.value.text = ''
    fileList.value = []
  } catch (error) {
    console.error('创建任务失败:', error)
    alert('创建任务失败，请重试')
  } finally {
    isLoading.value = false
  }
}

// 从持久化文章抽取
const handlePersistentArticlesExtract = async () => {
  if (!persistentArticlesForm.value.articlesDir) {
    return
  }
  
  try {
    isLoading.value = true
    
    // 调用真实API创建任务
    const task = await api.post('/api/tasks/', {
      type: '从持久化文章抽取',
      input: persistentArticlesForm.value.articlesDir,
      params: { articles_dir: persistentArticlesForm.value.articlesDir }
    })
    
    // 添加到任务列表
    taskStore.addTask({
      id: task.id,
      type: task.type,
      input: task.input,
      status: task.status,
      createdAt: task.created_at,
      graph_id: task.graph_id,
      crawl_stage: task.crawl_stage,
      current_round: task.current_round,
      urls_processed: task.urls_processed,
      urls_pending: task.urls_pending,
      articles_processed: task.articles_processed,
      articles_pending: task.articles_pending,
      average_url_time: task.average_url_time,
      average_article_time: task.average_article_time,
      estimated_time_remaining: task.estimated_time_remaining
    })
    
    // 重置表单
    persistentArticlesForm.value.articlesDir = ''
  } catch (error) {
    console.error('创建任务失败:', error)
    alert('创建任务失败，请重试')
  } finally {
    isLoading.value = false
  }
}
</script>

<style scoped>
.task-form {
  width: 100%;
  margin: 0;
}

.task-card {
  margin-bottom: 20px;
  padding: 10px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
}

/* 进度条样式 */
:deep(.el-progress) {
  margin-top: 20px;
  width: 100%;
}
</style>
