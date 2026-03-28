<template>
  <div class="launch-task-view">
    <el-row :gutter="20">
      <!-- 任务表单 -->
      <el-col :span="24">
        <TaskForm :show-types="showTypes"></TaskForm>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { ref } from 'vue'
import TaskForm from '../components/TaskForm.vue'

const props = defineProps({
  showTypes: {
    type: Array,
    default: () => ['oneClick', 'deepSearch', 'textBuild']
  }
})
</script>

<style scoped>
.launch-task-view {
  padding: 20px;
  width: 100%;
}
</style>
