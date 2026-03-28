import { defineStore } from 'pinia'

export const useTaskStore = defineStore('task', {
  state: () => ({
    currentTask: null,
    tasks: [
      {
        id: 1,
        type: '一键生成',
        input: '张三',
        status: '已完成',
        createdAt: '2026-01-01 10:00:00',
        result: {
          nodes: [
            { name: '张三', category: '人物' },
            { name: '机器学习', category: '领域' },
            { name: '深度学习', category: '领域' }
          ],
          links: [
            { source: '张三', target: '机器学习', relationship: '研究' },
            { source: '张三', target: '深度学习', relationship: '研究' }
          ]
        }
      },
      {
        id: 2,
        type: '从文本构建',
        input: '人工智能是计算机科学的一个分支...',
        status: '已完成',
        createdAt: '2026-01-01 11:00:00',
        result: {
          nodes: [
            { name: '人工智能', category: '领域' },
            { name: '计算机科学', category: '学科' }
          ],
          links: [
            { source: '人工智能', target: '计算机科学', relationship: '分支' }
          ]
        }
      }
    ],
    progress: 0
  }),
  actions: {
    addTask(task) {
      this.tasks.unshift(task)
    },
    updateTaskStatus(id, status) {
      const task = this.tasks.find(task => task.id === id)
      if (task) {
        task.status = status
      }
    },
    updateProgress(progress) {
      this.progress = progress
    },
    setCurrentTask(task) {
      this.currentTask = task
    }
  },
  getters: {
    getTaskById: (state) => (id) => {
      return state.tasks.find(task => task.id === id)
    }
  }
})
