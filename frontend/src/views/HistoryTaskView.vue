<template>
  <div class="history-task-view">
    <el-card shadow="hover">
      <template #header>
        <div class="card-header">
          <span>历史任务列表</span>
        </div>
      </template>
      <HistoryList></HistoryList>
    </el-card>
  </div>
</template>

<script setup>
import HistoryList from '../components/HistoryList.vue'
</script>

<style scoped>
.history-task-view {
  padding: 20px;
}
</style>
