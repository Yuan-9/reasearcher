<template>
  <div class="main-view">
    <!-- 顶部导航栏 -->
    <el-header class="header">
      <div class="header-content">
        <h1 class="title">科研人员知识图谱构建系统</h1>
      </div>
    </el-header>

    <!-- 主体内容区 -->
    <el-main class="main-content">
      <!-- 选项卡 -->
      <el-tabs v-model="activeTab" type="card">
        <el-tab-pane label="首页" name="home">
          <div class="home-tab-content">
            <!-- 一键生成 -->
            <el-row :gutter="20">
              <el-col :span="24">
                <TaskForm :show-types="['oneClick']"></TaskForm>
              </el-col>
            </el-row>
            
            <!-- 历史任务列表 -->
            <el-row :gutter="20" style="margin-top: 20px;">
              <el-col :span="24">
                <HistoryTaskView></HistoryTaskView>
              </el-col>
            </el-row>
          </div>
        </el-tab-pane>
        <el-tab-pane label="更多功能" name="more">
          <LaunchTaskView :show-types="['deepSearch', 'textBuild', 'persistentArticles']"></LaunchTaskView>
        </el-tab-pane>
      </el-tabs>
    </el-main>

    <!-- 底部信息栏 -->
    <el-footer class="footer">
      <div class="footer-content">
        <span>科研人员知识图谱构建系统 © 2026</span>
      </div>
    </el-footer>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import LaunchTaskView from './LaunchTaskView.vue'
import HistoryTaskView from './HistoryTaskView.vue'
import TaskForm from '../components/TaskForm.vue'

const activeTab = ref('home')
</script>

<style scoped>
.main-view {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

.header {
  background-color: #409eff;
  color: white;
  padding: 0 20px;
  box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
}

.header-content {
  display: flex;
  justify-content: space-between;
  align-items: center;
  height: 100%;
}

.title {
  margin: 0;
  font-size: 24px;
  font-weight: bold;
}

.main-content {
  flex: 1;
  padding: 0;
  background-color: #f5f7fa;
}

.footer {
  background-color: #f0f2f5;
  text-align: center;
  padding: 10px 0;
  color: #606266;
  font-size: 14px;
}

.home-tab-content {
  padding: 20px;
}
</style>
